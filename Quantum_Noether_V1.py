# Quantum_Noether 



"""
Quantum Noether V1 — nezavisne algebarske interakcije za Loto 7/39.

Algebarski prostor:
    x_i^2 = x_i
    sum_i x_i = 7

Izabrana biblioteka:
- indikatori svih 39 brojeva;
- svi parni clanovi unutar naucenog jezgra od osam brojeva;
- trojni clanovi unutar istog jezgra, kada ih validacija izabere.

Tacne zavisnosti uklanjaju se Gram-Schmidt postupkom
u kombinatornom skalarnom proizvodu nad prostorom sedmorki.

Kombinatorni skalarni proizvod definise bazu.
Ne namece uniformnu raspodelu konacnom modelu.

Model:
    E_theta(S) = alpha @ raw_features(S)
    P_theta(S) = exp(E_theta(S)) / Z_theta

Amplituda:
    psi_theta(S) = exp(E_theta(S)/2) / sqrt(Z_theta)

Hamiltonijan je dijagonalan u bazi kombinacija.
Dinamika imaginarne evolucije ostaje u sektoru sa sedam brojeva.
Ne pretpostavlja se odrzanje zbira loto brojeva kroz vreme.

Uslovljavanje:
raspodela narednog kola zavisi od broja clanova naucenog jezgra
koji su prisutni u poslednjem kolu.
Zajednicki model koristi sve trening prelaze.
Uslovni modeli regularizuju se prema zajednickom modelu.

To nije HMM: nema skrivenih stanja ni procene njihovih prelaza.
Kontekst je neposredno izracunat iz prethodnog kola.

Normalizacija:
iscrpno sabiranje stanja osmobrojnog jezgra;
preostali brojevi integrisu se elementarnim simetricnim polinomima.

NEXT:
enumeracija stanja jezgra i dinamicka optimizacija preostalih izbora.
Tacan maksimum uz najvise cetiri uzastopna broja.

Kvantni deo:
analiticke amplitude Gibbsovog stanja;
mali slucaj proverava se lokalnim Qiskit statevectorom.

Ucenje, momenti i optimizacija NEXT-a su klasicni.
Ne tvrdi se kvantno ubrzanje.
Ne materijalizuje se puni statevector sedam 6-qubitnih registara.

CSV:
bez hedera;
sedam razlicitih brojeva po redu;
od najstarijeg do najnovijeg kola.
Poslednji red je poslednje odigrano kolo.

Nema slucajnog generisanja, mesanja, dopunjavanja ili zaokruzivanja.
"""

import gc
import itertools
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp

from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97_loto_2988.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4732_k97_loto_plus_1744.csv"),
)



N = 39
K = 7
CORE_SIZE = 8
MAX_RUN = 4

DEGREES = (2, 3)
REGULARIZATIONS = (0.03, 0.10)

TRAIN_FRACTION = 0.70
TEST_START_FRACTION = 0.85

GRADIENT_TOLERANCE = 1e-6
MAX_NEWTON_ITERATIONS = 150

DETAILS = False


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"CSV nije pronadjen: {path}")

    rows = []

    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()

            if not line:
                continue

            fields = [
                part.strip().strip('"').strip("'")
                for part in re.split(r"[;,\s]+", line)
                if part.strip()
            ]

            if len(fields) != K:
                raise ValueError(
                    f"Red {line_number}: ocekujem tacno sedam brojeva."
                )

            if any(re.fullmatch(r"\d+", part) is None for part in fields):
                raise ValueError(
                    f"Red {line_number}: potreban je CSV bez hedera "
                    "sa celim brojevima."
                )

            row = [int(part) for part in fields]

            if (
                len(set(row)) != K
                or min(row) < 1
                or max(row) > N
            ):
                raise ValueError(
                    f"Red {line_number}: neispravna Loto 7/39 kombinacija."
                )

            rows.append(sorted(number - 1 for number in row))

    if len(rows) < 300:
        raise ValueError(
            "Potrebno je najmanje 300 kola za trening, validaciju i test."
        )

    return np.asarray(rows, dtype=np.int64)


def encode(draws, count):
    encoded = np.zeros((len(draws), count), dtype=np.float64)
    encoded[np.arange(len(draws))[:, None], draws] = 1.0
    return encoded


def lagged_correlation(previous, following):
    previous = previous - previous.mean(axis=0)
    following = following - following.mean(axis=0)

    left_scale = np.sqrt(np.mean(following * following, axis=0))
    right_scale = np.sqrt(np.mean(previous * previous, axis=0))

    denominator = np.outer(left_scale, right_scale)
    denominator = np.maximum(denominator, 1e-12)

    return (following.T @ previous / len(previous)) / denominator


def learn_core(training_encoded):
    """
    Izbor jezgra samo iz pocetnog treninga.

    Prednost imaju vremenske veze ciji se znak i jacina
    podudaraju u dve uzastopne polovine treninga.
    """
    previous = training_encoded[:-1]
    following = training_encoded[1:]
    split = len(previous) // 2

    first = lagged_correlation(
        previous[:split], following[:split]
    )
    second = lagged_correlation(
        previous[split:], following[split:]
    )

    agreement = first * second
    score = 0.5 * (
        agreement.sum(axis=0) + agreement.sum(axis=1)
    )

    ranked = sorted(
        range(training_encoded.shape[1]),
        key=lambda node: (-score[node], node),
    )

    return np.asarray(sorted(ranked[:CORE_SIZE]), dtype=np.int64)


@njit
def elementary(weights, picks):
    coefficients = np.zeros(picks + 1)
    coefficients[0] = 1.0

    for weight in weights:
        for degree in range(picks, 0, -1):
            coefficients[degree] += weight * coefficients[degree - 1]

    return coefficients


@njit
def outside_moments(weights, picks):
    """
    Uslovni momenti izbora tacno r brojeva, r=0..picks,
    iz skupa van jezgra.
    """
    count = len(weights)
    partition = elementary(weights, picks)

    first = np.zeros((picks + 1, count))
    second = np.zeros((picks + 1, count, count))

    for left in range(count):
        excluded = np.zeros(picks + 1)
        excluded[0] = 1.0

        for node in range(count):
            if node == left:
                continue

            for degree in range(picks, 0, -1):
                excluded[degree] += (
                    weights[node] * excluded[degree - 1]
                )

        for selected in range(1, picks + 1):
            if partition[selected] > 0.0:
                value = (
                    weights[left] * excluded[selected - 1]
                    / partition[selected]
                )
                first[selected, left] = value
                second[selected, left, left] = value

        for right in range(left + 1, count):
            excluded_pair = np.zeros(picks + 1)
            excluded_pair[0] = 1.0

            for node in range(count):
                if node == left or node == right:
                    continue

                for degree in range(picks, 0, -1):
                    excluded_pair[degree] += (
                        weights[node] * excluded_pair[degree - 1]
                    )

            for selected in range(2, picks + 1):
                if partition[selected] > 0.0:
                    value = (
                        weights[left] * weights[right]
                        * excluded_pair[selected - 2]
                        / partition[selected]
                    )
                    second[selected, left, right] = value
                    second[selected, right, left] = value

    return partition, first, second


class QuotientGeometry:
    def __init__(self, count, picks, core, degree):
        self.count = int(count)
        self.picks = int(picks)
        self.core = np.asarray(sorted(core), dtype=np.int64)
        self.degree = int(degree)

        core_set = set(self.core.tolist())
        self.outside = np.asarray([
            node for node in range(count) if node not in core_set
        ], dtype=np.int64)

        if len(self.outside) == 0:
            raise ValueError("Potrebni su i brojevi van jezgra.")

        self.terms = [(node,) for node in range(count)]

        for order in range(2, degree + 1):
            self.terms.extend(
                itertools.combinations(self.core.tolist(), order)
            )

        self.masks = [
            sum(1 << int(node) for node in term)
            for term in self.terms
        ]
        self.width = len(self.terms)

        # Tacni momenti monomijala u kombinatornom skalarnom proizvodu.
        inclusion = np.zeros(2 * degree + 1)
        inclusion[0] = 1.0

        for order in range(1, len(inclusion)):
            if order <= picks:
                inclusion[order] = (
                    inclusion[order - 1]
                    * (picks - order + 1)
                    / (count - order + 1)
                )

        self.mean = np.array([
            inclusion[len(term)] for term in self.terms
        ])

        second = np.empty((self.width, self.width))

        for left in range(self.width):
            for right in range(left, self.width):
                union_size = (
                    self.masks[left] | self.masks[right]
                ).bit_count()

                value = (
                    inclusion[union_size]
                    if union_size < len(inclusion)
                    else 0.0
                )
                second[left, right] = value
                second[right, left] = value

        self.gram = second - np.outer(self.mean, self.mean)
        self.transform = self._independent_basis()
        self.dimension = self.transform.shape[1]

        outside_mask = sum(1 << int(node) for node in self.outside)
        self.core_columns = np.asarray([
            index
            for index, mask in enumerate(self.masks)
            if mask & outside_mask == 0
        ], dtype=np.int64)

        local_rows = []
        forced_rows = []
        remaining_rows = []

        for code in range(1 << len(self.core)):
            selected_count = code.bit_count()
            remaining = picks - selected_count

            if remaining < 0 or remaining > len(self.outside):
                continue

            selected_mask = 0
            forced = np.full(count, -1, dtype=np.int8)

            for position, node in enumerate(self.core):
                chosen = (code >> position) & 1
                forced[node] = chosen

                if chosen:
                    selected_mask |= 1 << int(node)

            local_rows.append([
                float(
                    selected_mask & self.masks[index]
                    == self.masks[index]
                )
                for index in self.core_columns
            ])
            forced_rows.append(forced)
            remaining_rows.append(remaining)

        self.local = np.asarray(local_rows, dtype=np.float64)
        self.forced = np.asarray(forced_rows, dtype=np.int8)
        self.remaining = np.asarray(remaining_rows, dtype=np.int64)

        self.interaction_local_columns = np.flatnonzero(
            self.core_columns >= count
        )

    def _independent_basis(self):
        columns = []

        for index in range(self.width):
            vector = np.zeros(self.width)
            vector[index] = 1.0

            if columns:
                previous = np.column_stack(columns)

                # Dva prolaza umanjuju numericki gubitak ortogonalnosti.
                for _ in range(2):
                    projection = previous.T @ (self.gram @ vector)
                    vector -= previous @ projection

            norm_squared = float(vector @ self.gram @ vector)

            if norm_squared > 1e-11:
                columns.append(vector / math.sqrt(norm_squared))

        if not columns:
            raise RuntimeError("Nije dobijena nezavisna algebarska baza.")

        transform = np.column_stack(columns)
        check = transform.T @ self.gram @ transform

        if not np.allclose(
            check, np.eye(len(columns)), atol=1e-7, rtol=1e-7
        ):
            raise RuntimeError("Algebarska baza nije prosla proveru.")

        return transform

    def raw_features(self, encoded):
        columns = [
            np.prod(encoded[:, term], axis=1)
            for term in self.terms
        ]
        return np.column_stack(columns)

    def log_partition(self, alpha):
        outside_fields = alpha[self.outside]
        shift = float(np.max(outside_fields))
        weights = np.exp(outside_fields - shift)
        partition = elementary(weights, self.picks)

        needed = partition[self.remaining]

        if np.any(needed <= 0.0):
            raise FloatingPointError("Neispravan spoljasnji normalizator.")

        log_mass = (
            self.local @ alpha[self.core_columns]
            + self.remaining * shift
            + np.log(needed)
        )

        return float(logsumexp(log_mass))

    def moments(self, alpha):
        outside_fields = alpha[self.outside]
        shift = float(np.max(outside_fields))
        weights = np.exp(outside_fields - shift)

        partition, first, second = outside_moments(
            weights, self.picks
        )

        needed = partition[self.remaining]

        if np.any(needed <= 0.0):
            raise FloatingPointError("Neispravan normalizator momenata.")

        log_mass = (
            self.local @ alpha[self.core_columns]
            + self.remaining * shift
            + np.log(needed)
        )
        log_z = float(logsumexp(log_mass))
        probabilities = np.exp(log_mass - log_z)

        count_mass = np.bincount(
            self.remaining,
            weights=probabilities,
            minlength=self.picks + 1,
        )

        mean = np.zeros(self.width)
        mean[self.core_columns] = probabilities @ self.local
        mean[self.outside] = count_mass @ first

        raw_second = np.zeros((self.width, self.width))

        raw_second[np.ix_(self.core_columns, self.core_columns)] = (
            self.local.T @ (probabilities[:, None] * self.local)
        )

        raw_second[np.ix_(self.outside, self.outside)] = (
            np.tensordot(count_mass, second, axes=(0, 0))
        )

        grouped_core = np.zeros((
            self.picks + 1,
            len(self.core_columns),
        ))

        for selected in range(self.picks + 1):
            rows = self.remaining == selected
            if np.any(rows):
                grouped_core[selected] = (
                    probabilities[rows] @ self.local[rows]
                )

        cross = first.T @ grouped_core

        raw_second[np.ix_(self.outside, self.core_columns)] = cross
        raw_second[np.ix_(self.core_columns, self.outside)] = cross.T

        covariance = raw_second - np.outer(mean, mean)
        covariance = 0.5 * (covariance + covariance.T)

        if not (
            np.isfinite(log_z)
            and np.all(np.isfinite(mean))
            and np.all(np.isfinite(covariance))
        ):
            raise FloatingPointError("Momenti nisu numericki ispravni.")

        return log_z, mean, covariance


def fit_distribution(
    geometry,
    empirical_mean,
    regularization,
    reference=None,
    initial=None,
):
    dimension = geometry.dimension

    if reference is None:
        reference = np.zeros(dimension)

    if initial is None:
        theta = reference.copy()
    else:
        theta = initial.copy()

    last_report = time.monotonic()

    for iteration in range(MAX_NEWTON_ITERATIONS):
        alpha = geometry.transform @ theta
        log_z, mean, covariance = geometry.moments(alpha)
        difference = theta - reference

        value = (
            log_z
            - empirical_mean @ alpha
            + 0.5 * regularization * np.dot(difference, difference)
        )

        gradient = (
            geometry.transform.T @ (mean - empirical_mean)
            + regularization * difference
        )

        maximum_gradient = float(np.max(np.abs(gradient)))

        if maximum_gradient <= GRADIENT_TOLERANCE:
            return theta, alpha, log_z

        hessian = (
            geometry.transform.T @ covariance @ geometry.transform
            + regularization * np.eye(dimension)
        )
        hessian = 0.5 * (hessian + hessian.T)

        factor = cho_factor(hessian, check_finite=False)
        direction = cho_solve(factor, gradient, check_finite=False)
        descent = float(gradient @ direction)

        if not np.isfinite(descent) or descent <= 0.0:
            raise RuntimeError("Newtonov pravac nije ispravan.")

        step = 1.0
        accepted = False

        for _ in range(45):
            candidate = theta - step * direction
            candidate_alpha = geometry.transform @ candidate
            candidate_difference = candidate - reference

            try:
                candidate_log_z = geometry.log_partition(candidate_alpha)
                candidate_value = (
                    candidate_log_z
                    - empirical_mean @ candidate_alpha
                    + 0.5 * regularization
                    * np.dot(candidate_difference, candidate_difference)
                )
            except (FloatingPointError, OverflowError):
                candidate_value = np.inf

            if (
                np.isfinite(candidate_value)
                and candidate_value <= value - 1e-4 * step * descent
            ):
                theta = candidate
                accepted = True
                break

            step *= 0.5

        if not accepted:
            raise RuntimeError(
                "Newtonova pretraga koraka nije uspela; "
                f"gradijent={maximum_gradient:.6g}."
            )

        now = time.monotonic()

        if now - last_report >= 30:
            print(
                f"Ucenje: iteracija {iteration + 1}"
                f" | gradijent: {maximum_gradient:.6g}.",
                flush=True,
            )
            last_report = now

    raise RuntimeError("Ucenje nije dostiglo zadati prag gradijenta.")


def fit_conditional_model(
    geometry, raw, contexts, fit_end, regularization
):
    """
    Trening ciljevi: redovi 1, ..., fit_end-1.
    Njihovi konteksti: prethodni redovi 0, ..., fit_end-2.
    """
    training_targets = raw[1:fit_end]
    training_contexts = contexts[:fit_end - 1]

    empirical = training_targets.mean(axis=0)

    common_theta, common_alpha, common_log_z = fit_distribution(
        geometry,
        empirical,
        regularization,
    )

    alpha_by_context = np.tile(
        common_alpha, (geometry.picks + 1, 1)
    )
    log_z_by_context = np.full(
        geometry.picks + 1, common_log_z
    )
    observations = np.bincount(
        training_contexts,
        minlength=geometry.picks + 1,
    )

    total = len(training_targets)

    for context in range(geometry.picks + 1):
        selected = training_contexts == context
        number = int(selected.sum())

        if number == 0:
            continue

        # Retki konteksti snaznije se vezuju za zajednicki model.
        local_regularization = regularization * total / number
        local_mean = training_targets[selected].mean(axis=0)

        _, alpha, log_z = fit_distribution(
            geometry,
            local_mean,
            local_regularization,
            reference=common_theta,
            initial=common_theta,
        )

        alpha_by_context[context] = alpha
        log_z_by_context[context] = log_z

    return {
        "alpha": alpha_by_context,
        "log_z": log_z_by_context,
        "observations": observations,
    }


def evaluate_nll(model, raw, contexts, start, end):
    target_rows = raw[start:end]
    previous_contexts = contexts[start - 1:end - 1]

    if len(target_rows) != len(previous_contexts):
        raise RuntimeError("NLL ulazi nisu hronoloski poravnati.")

    losses = (
        model["log_z"][previous_contexts]
        - np.sum(
            target_rows * model["alpha"][previous_contexts],
            axis=1,
        )
    )

    if not np.all(np.isfinite(losses)):
        raise FloatingPointError("NLL nije numericki ispravan.")

    return float(losses.mean())


@njit
def optimize_core_patterns(fields, forced_patterns, interaction, picks, max_run):
    """
    Tacna eliminacija:
    - razmatra se svako moguce stanje jezgra;
    - ostatak se optimizuje po broju izbora i duzini tekuceg niza.
    """
    count = len(fields)
    best_value = -np.inf
    best_mask = np.int64(-1)

    for pattern in range(len(forced_patterns)):
        scores = np.full((picks + 1, max_run + 1), -np.inf)
        masks = np.zeros((picks + 1, max_run + 1), dtype=np.int64)
        scores[0, 0] = 0.0

        for node in range(count):
            following = np.full_like(scores, -np.inf)
            next_masks = np.zeros_like(masks)
            forced = forced_patterns[pattern, node]

            for selected in range(picks + 1):
                for run in range(max_run + 1):
                    value = scores[selected, run]

                    if not np.isfinite(value):
                        continue

                    if forced != 1:
                        if value > following[selected, 0]:
                            following[selected, 0] = value
                            next_masks[selected, 0] = masks[selected, run]

                    if (
                        forced != 0
                        and selected < picks
                        and run < max_run
                    ):
                        candidate = value + fields[node]

                        if candidate > following[selected + 1, run + 1]:
                            following[selected + 1, run + 1] = candidate
                            next_masks[selected + 1, run + 1] = (
                                masks[selected, run]
                                | (np.int64(1) << node)
                            )

            scores = following
            masks = next_masks

        for run in range(max_run + 1):
            candidate = scores[picks, run] + interaction[pattern]

            if candidate > best_value:
                best_value = candidate
                best_mask = masks[picks, run]

    return best_mask, best_value


def decode_next(geometry, alpha, max_run):
    local_columns = geometry.interaction_local_columns

    if len(local_columns):
        interaction = (
            geometry.local[:, local_columns]
            @ alpha[geometry.core_columns[local_columns]]
        )
    else:
        interaction = np.zeros(len(geometry.local))

    mask, value = optimize_core_patterns(
        alpha[:geometry.count],
        geometry.forced,
        interaction,
        geometry.picks,
        max_run,
    )

    if mask < 0 or not np.isfinite(value):
        raise RuntimeError("NEXT optimizacija nije pronasla resenje.")

    combination = [
        node
        for node in range(geometry.count)
        if mask & (1 << node)
    ]

    return combination, float(value)


def longest_run(combination):
    longest = 0
    current = 0
    previous = None

    for number in sorted(combination):
        current = current + 1 if previous == number - 1 else 1
        longest = max(longest, current)
        previous = number

    return longest


def internal_checks():
    count = 8
    picks = 3
    core = np.array([0, 3, 6], dtype=np.int64)

    geometry = QuotientGeometry(count, picks, core, 3)
    combinations = np.asarray(
        list(itertools.combinations(range(count), picks)),
        dtype=np.int64,
    )
    encoded = encode(combinations, count)
    raw = geometry.raw_features(encoded)

    # Provera identiteta na celom malom prostoru.
    if not np.all(encoded.sum(axis=1) == picks):
        raise RuntimeError("Provera broja izbora nije prosla.")

    for node in range(count):
        lhs = encoded[:, node] * (
            encoded.sum(axis=1) - encoded[:, node]
        )
        rhs = (picks - 1) * encoded[:, node]

        if not np.array_equal(lhs, rhs):
            raise RuntimeError("Algebarski identitet nije prosao proveru.")

    basis = (raw - geometry.mean) @ geometry.transform

    if not np.allclose(
        basis.T @ basis / len(basis),
        np.eye(geometry.dimension),
        atol=1e-8,
    ):
        raise RuntimeError("Nezavisna baza nije prosla iscrpnu proveru.")

    if geometry.dimension >= geometry.width:
        raise RuntimeError("Nije uklonjena poznata algebarska zavisnost.")

    theta = np.linspace(-0.12, 0.10, geometry.dimension)
    alpha = geometry.transform @ theta

    energies = raw @ alpha
    exact_log_z = float(logsumexp(energies))
    probabilities = np.exp(energies - exact_log_z)

    log_z, mean, covariance = geometry.moments(alpha)
    brute_mean = probabilities @ raw
    centered = raw - brute_mean

    brute_covariance = (
        centered.T @ (probabilities[:, None] * centered)
    )

    if not np.isclose(log_z, exact_log_z, atol=1e-10):
        raise RuntimeError("Normalizator nije prosao iscrpnu proveru.")

    if not np.allclose(mean, brute_mean, atol=1e-10):
        raise RuntimeError("Prvi momenti nisu prosli proveru.")

    if not np.allclose(covariance, brute_covariance, atol=1e-9):
        raise RuntimeError("Drugi momenti nisu prosli proveru.")

    empirical = raw[::3].mean(axis=0)
    regularization = 0.1

    def objective(values):
        current_alpha = geometry.transform @ values
        current_log_z, current_mean, current_covariance = geometry.moments(
            current_alpha
        )

        value = (
            current_log_z
            - empirical @ current_alpha
            + 0.5 * regularization * np.dot(values, values)
        )
        gradient = (
            geometry.transform.T @ (current_mean - empirical)
            + regularization * values
        )
        hessian = (
            geometry.transform.T @ current_covariance @ geometry.transform
            + regularization * np.eye(geometry.dimension)
        )
        return value, gradient, hessian

    _, gradient, hessian = objective(theta)
    step = 1e-5

    for index in range(len(theta)):
        plus = theta.copy()
        minus = theta.copy()
        plus[index] += step
        minus[index] -= step

        finite_gradient = (
            objective(plus)[0] - objective(minus)[0]
        ) / (2.0 * step)
        finite_column = (
            objective(plus)[1] - objective(minus)[1]
        ) / (2.0 * step)

        if not np.isclose(
            gradient[index], finite_gradient, atol=2e-6, rtol=2e-5
        ):
            raise RuntimeError("Gradijent nije prosao proveru.")

        if not np.allclose(
            hessian[:, index], finite_column, atol=2e-5, rtol=2e-4
        ):
            raise RuntimeError("Hessian nije prosao proveru.")

    decoded, optimum = decode_next(geometry, alpha, max_run=2)

    feasible = [
        value
        for combination, value in zip(combinations, energies)
        if longest_run(combination) <= 2
    ]

    if (
        len(decoded) != picks
        or longest_run(decoded) > 2
        or not np.isclose(optimum, max(feasible), atol=1e-10)
    ):
        raise RuntimeError("NEXT optimizacija nije prosla iscrpnu proveru.")

    # Lokalna provera amplituda i sektora sa tacno picks izbora.
    state = np.zeros(1 << count, dtype=np.complex128)

    for combination, probability in zip(combinations, probabilities):
        mask = sum(1 << int(node) for node in combination)
        state[mask] = math.sqrt(probability)

    circuit = QuantumCircuit(count)
    circuit.append(StatePreparation(state), list(range(count)))
    actual = np.asarray(Statevector.from_instruction(circuit).data)

    if not np.allclose(np.abs(actual) ** 2, np.abs(state) ** 2, atol=1e-10):
        raise RuntimeError("Qiskit provera amplituda nije prosla.")

    outside_mass = sum(
        abs(actual[index]) ** 2
        for index in range(len(actual))
        if index.bit_count() != picks
    )

    if outside_mass > 1e-10:
        raise RuntimeError("Amplituda je izasla iz dozvoljenog sektora.")


def process_csv(path):
    print()
    print("CSV:", path.name, flush=True)

    draws = read_csv(path)
    encoded = encode(draws, N)

    train_end = int(len(draws) * TRAIN_FRACTION)
    test_start = int(len(draws) * TEST_START_FRACTION)

    core = learn_core(encoded[:train_end])
    contexts = encoded[:, core].sum(axis=1).astype(np.int64)

    best = None

    for degree in DEGREES:
        geometry = QuotientGeometry(N, K, core, degree)
        raw = geometry.raw_features(encoded)

        for regularization in REGULARIZATIONS:
            print(
                f"Ucenje: stepen={degree}"
                f" | nezavisni clanovi={geometry.dimension}"
                f" | reg={regularization:g}.",
                flush=True,
            )

            model = fit_conditional_model(
                geometry,
                raw,
                contexts,
                train_end,
                regularization,
            )

            validation_nll = evaluate_nll(
                model,
                raw,
                contexts,
                train_end,
                test_start,
            )

            if best is None or validation_nll < best["nll"]:
                best = {
                    "degree": degree,
                    "reg": regularization,
                    "nll": validation_nll,
                }

    print(
        f"Validacija NLL: {best['nll']:.6f}"
        f" | stepen: {best['degree']}"
        f" | reg: {best['reg']:g}",
        flush=True,
    )

    geometry = QuotientGeometry(N, K, core, best["degree"])
    raw = geometry.raw_features(encoded)

    print("Ucenje modela za test.", flush=True)
    test_model = fit_conditional_model(
        geometry,
        raw,
        contexts,
        test_start,
        best["reg"],
    )

    test_nll = evaluate_nll(
        test_model,
        raw,
        contexts,
        test_start,
        len(draws),
    )
    print(f"Test NLL: {test_nll:.6f}", flush=True)

    # Test ne menja prethodno izabranu strukturu ni regularizaciju.
    print(
        "Zavrsno ucenje: svi istorijski prelazi, "
        "ukljucujuci poslednje kolo.",
        flush=True,
    )
    final_model = fit_conditional_model(
        geometry,
        raw,
        contexts,
        len(draws),
        best["reg"],
    )

    # Kontekst narednog kola dolazi iz poslednjeg odigranog kola.
    next_context = int(contexts[-1])
    alpha = final_model["alpha"][next_context]
    log_z = final_model["log_z"][next_context]

    print(
        "NEXT: eliminacija stanja jezgra i tacna dinamicka optimizacija.",
        flush=True,
    )
    prediction, optimum = decode_next(
        geometry,
        alpha,
        MAX_RUN,
    )

    if (
        len(prediction) != K
        or len(set(prediction)) != K
        or longest_run(prediction) > MAX_RUN
    ):
        raise RuntimeError("NEXT kombinacija nije ispravna.")

    candidate_encoded = np.zeros((1, N))
    candidate_encoded[0, prediction] = 1.0
    candidate_raw = geometry.raw_features(candidate_encoded)[0]
    checked_energy = float(candidate_raw @ alpha)

    if not np.isclose(checked_energy, optimum, atol=1e-9, rtol=1e-10):
        raise RuntimeError("NEXT energija nije pravilno izracunata.")

    checked_log_z = geometry.log_partition(alpha)

    if not np.isclose(checked_log_z, log_z, atol=1e-9, rtol=1e-10):
        raise RuntimeError("Zavrsni normalizator nije uskladjen.")

    log_probability = optimum - log_z

    if not np.isfinite(log_probability) or log_probability > 1e-9:
        raise RuntimeError("NEXT verovatnoca nije ispravna.")

    prediction = [number + 1 for number in prediction]
    last_draw = (draws[-1] + 1).tolist()

    print("Poslednje kolo:", last_draw)
    print("NEXT:", prediction, flush=True)

    if prediction == last_draw:
        print("PROVERA: NEXT se poklapa sa poslednjim kolom.")

    if final_model["observations"][next_context] == 0:
        print(
            "PROVERA: za ovaj kontekst nema ranijih prelaza; "
            "koristi se zajednicka naucena raspodela."
        )

    if DETAILS:
        print("Uceno jezgro:", (core + 1).tolist())
        print("Broj sirovih clanova:", geometry.width)
        print("Broj nezavisnih clanova:", geometry.dimension)
        print("NEXT kontekst:", next_context)
        print("NEXT log-verovatnoca:", f"{log_probability:.8f}")

    return {
        "path": path,
        "draws": draws,
        "prediction": prediction,
        "log_probability": float(log_probability),
    }


def main():
    print("Quantum Noether V1: nezavisna algebarska baza.")
    print("Ucena Gibbsova raspodela sa parnim i trojnim interakcijama.")
    print("Tacan NLL sedmorke; ucenje i NEXT optimizacija su klasicni.")
    print("Lokalna provera amplituda prema Qiskitu.")
    print("Bez slucajnog generisanja; najvise cetiri uzastopna broja.")
    print("Pokretanje internih provera.", flush=True)

    internal_checks()
    print("Interne provere: prosle.", flush=True)

    results = []
    failed = False

    for path in FILES:
        try:
            result = process_csv(path)

            for previous in results:
                if result["prediction"] == previous["prediction"]:
                    same_data = np.array_equal(
                        result["draws"],
                        previous["draws"],
                    )
                    print(
                        "PROVERA: isti NEXT za",
                        previous["path"].name,
                        "i",
                        path.name,
                    )
                    print(
                        "CSV sadrzaji su",
                        "isti." if same_data else "razliciti.",
                    )

            results.append(result)

        except KeyboardInterrupt:
            print()
            print("Obrada prekinuta korisnickim zahtevom.")
            return 130

        except Exception as exc:
            failed = True
            print("STOP za ovaj CSV:", exc, flush=True)

            if DETAILS:
                import traceback
                traceback.print_exc()

        finally:
            gc.collect()

    if failed:
        print()
        print("Obrada nije kompletna: neki CSV-ovi nisu prosli provere.")
        return 1

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print()
        print("Obrada prekinuta korisnickim zahtevom.")
        sys.exit(130)
    except Exception:
        # Puna lokacija eventualne greske u internim proverama.
        import traceback
        traceback.print_exc()
        sys.exit(1)



"""
Quantum Noether V1: nezavisna algebarska baza.
Ucena Gibbsova raspodela sa parnim i trojnim interakcijama.
Tacan NLL sedmorke; ucenje i NEXT optimizacija su klasicni.
Lokalna provera amplituda prema Qiskitu.
Bez slucajnog generisanja; najvise cetiri uzastopna broja.
Pokretanje internih provera.
Interne provere: prosle.

CSV: loto7_4732_k97.csv
Ucenje: stepen=2 | nezavisni clanovi=66 | reg=0.03.
Ucenje: stepen=2 | nezavisni clanovi=66 | reg=0.1.
Ucenje: stepen=3 | nezavisni clanovi=122 | reg=0.03.
Ucenje: stepen=3 | nezavisni clanovi=122 | reg=0.1.
Validacija NLL: 16.566721 | stepen: 2 | reg: 0.1
Ucenje modela za test.
Test NLL: 16.554775
Zavrsno ucenje: svi istorijski prelazi, ukljucujuci poslednje kolo.
NEXT: eliminacija stanja jezgra i tacna dinamicka optimizacija.
Poslednje kolo: [2, 7, 19, 24, 31, 34, 38]
NEXT: [6, 7, 13, 14, 28, 34, 36]

CSV: loto7_4732_k97_loto_2988.csv
Ucenje: stepen=2 | nezavisni clanovi=66 | reg=0.03.
Ucenje: stepen=2 | nezavisni clanovi=66 | reg=0.1.
Ucenje: stepen=3 | nezavisni clanovi=122 | reg=0.03.
Ucenje: stepen=3 | nezavisni clanovi=122 | reg=0.1.
Validacija NLL: 16.581323 | stepen: 2 | reg: 0.1
Ucenje modela za test.
Test NLL: 16.578127
Zavrsno ucenje: svi istorijski prelazi, ukljucujuci poslednje kolo.
NEXT: eliminacija stanja jezgra i tacna dinamicka optimizacija.
Poslednje kolo: [8, 13, 27, 29, 30, 33, 38]
NEXT: [1, 5, 8, 23, 27, 29, 37]

CSV: loto7_4732_k97_loto_plus_1744.csv
Ucenje: stepen=2 | nezavisni clanovi=66 | reg=0.03.
Ucenje: stepen=2 | nezavisni clanovi=66 | reg=0.1.
Ucenje: stepen=3 | nezavisni clanovi=122 | reg=0.03.
Ucenje: stepen=3 | nezavisni clanovi=122 | reg=0.1.
Validacija NLL: 16.645464 | stepen: 2 | reg: 0.1
Ucenje modela za test.
Test NLL: 16.602264
Zavrsno ucenje: svi istorijski prelazi, ukljucujuci poslednje kolo.
NEXT: eliminacija stanja jezgra i tacna dinamicka optimizacija.
Poslednje kolo: [2, 7, 19, 24, 31, 34, 38]
NEXT: [1, 2, 21, 30, 32, 34, 38]
"""



"""
Emmy Noether: algebarski nezavisne interakcije. 

- Simetrija redosleda: ista sedmorka mora imati istu verovatnoću bez obzira na raspored brojeva u redu. 
- Uklanjanje matematički suvišnih interakcija: kod indikatora prisustva brojeva važi \(x_i^2=x_i\) i \(\sum_i x_i=7\). 
  Zato, na primer,\[
  \sum_{j\ne i}x_ix_j=6x_i.
  \]
  Dakle, pojedinačni, parni i viši članovi nisu svi nezavisni. Njihovo nekontrolisano uključivanje može otežati učenje i učiniti koeficijente nestabilnim.
- Teorema o održanju: ne daje osnov da proizvoljno nametnemo očuvanje zbira loto brojeva ili neku „energiju“ između kola. Ona zahteva odgovarajuću simetriju matematičkog sistema. 

Model raspodele u kome se prvo uklone tačne algebarske zavisnosti, a zatim uče nezavisni doprinosi parova, trojki i viših grupa.
Potencijal je u stabilnijem učenju složenijih zavisnosti sa manje suvišnih parametara. 

Uklanja tačne algebarske zavisnosti između pojedinačnih, parnih i trojnih članova, pa uči njihove nezavisne doprinose raspodeli naredne sedmorke. 

Osnova je Gibbsova raspodela nad sedmorkama, sa parnim i trojnim interakcijama u učenom jezgru od osam brojeva. Algebarska redukcija uklanja duplirane parametre, a tačna normalizacija i NEXT pretraga koriste razdvajanje tog jezgra od preostalih brojeva, bez iscrpnog prolaska kroz sve kombinacije.

Nezavisna algebarska baza, uči pojedinačne, parne i trojne doprinose i računa tačan NLL sedmorke. 

Matematička podloga za uklanjanje suvišnih polinoma na prostoru sa fiksnim brojem izbora: Filmus i Mossel — Harmonicity and Invariance on Slices of the Boolean Cube.
"""
