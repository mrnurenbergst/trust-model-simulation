# =====================================================================
# ЕДИНЫЙ ПРОГРАММНЫЙ ПРОТОТИП ИМИТАЦИОННОЙ МОДЕЛИ TRUST(t)
# =====================================================================
# Назначение:
# 1) построение графиков для сценариев 1-3;
# 2) расчет метрик по таблице 5 в трехклассовой постановке
#    ALLOW / STEP-UP / DENY;
# 3) дополнительные эксперименты:
#    - Compliance ≠ Trust
#    - сравнение с baseline
#    - сегментный кейс SystemTrust(t)
#
# ВАЖНО:
# Ground Truth формируется не моделью Trust(t), а заранее заданными
# policy-rules:
#   - нарушение обязательного гейта -> DENY
#   - существенное отклонение без терминальной компрометации -> STEP-UP
#   - штатный режим -> ALLOW
# =====================================================================

import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# =====================================================================
# 1. БАЗОВЫЕ ПАРАМЕТРЫ МОДЕЛИ
# =====================================================================

BASE_W = {'I': 0.3, 'D': 0.2, 'B': 0.3, 'C': 0.1, 'H': 0.1}
BASE_THETA_A = 0.70
BASE_THETA_D = 0.30

PRIV_THETA_A = 0.95
PRIV_THETA_D = 0.80

DEFAULT_SIGMA = {'I': 0.02, 'D': 0.02, 'B': 0.03, 'C': 0.03, 'H': 0.00}

RESULTS_DIR = Path('results')

# =====================================================================
# 2. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =====================================================================

def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Ограничение значения диапазоном [lo; hi]."""
    return max(lo, min(hi, value))


def add_noise(value: float, rng: np.random.Generator, sigma: float = 0.02) -> float:
    """Добавление гауссовского шума к значению с последующим clamp."""
    return clamp(value + rng.normal(0, sigma))


def calculate_trust(x: dict, g: int = 1, weights: dict = BASE_W) -> float:
    """Расчет итогового Trust(t) = G(t) * sum(w_k * X_k)."""
    trust_base = (
        weights['I'] * x['I'] +
        weights['D'] * x['D'] +
        weights['B'] * x['B'] +
        weights['C'] * x['C'] +
        weights['H'] * x['H']
    )
    return g * trust_base


def decision_engine(
    x: dict,
    g: int = 1,
    theta_a: float = BASE_THETA_A,
    theta_d: float = BASE_THETA_D,
    weights: dict = BASE_W,
    force_stepup: bool = False
):
    """
    Трехклассовая маршрутизация:

    ALLOW / STEP-UP / DENY

    Логика:
    1) нарушение обязательного гейта или падение Trust(t) ниже theta_d -> DENY;
    2) policy-driven оператор O_ContextStepUp -> STEP-UP;
    3) зона между theta_d и theta_a -> STEP-UP;
    4) иначе -> ALLOW.
    """
    trust = calculate_trust(x, g=g, weights=weights)

    if g == 0 or trust < theta_d:
        return 'DENY', trust

    if force_stepup:
        return 'STEP-UP', trust

    if trust < theta_a:
        return 'STEP-UP', trust

    return 'ALLOW', trust

def color_for_decision(decision: str) -> str:
    """Цветовая маркировка решения для графиков."""
    if decision == 'ALLOW':
        return 'green'
    if decision == 'STEP-UP':
        return 'orange'
    return 'red'


def format_percent(x: float) -> str:
    """Форматирование доли в проценты."""
    return f"{x * 100:.1f}%"


# =====================================================================
# 3. МЕТРИКИ В ТРЕХКЛАССОВОЙ ПОСТАНОВКЕ
# =====================================================================

def calculate_flap_rate(decisions: list) -> float:
    """
    Flap Rate = число смен решений / длина сеанса.
    Учитываются переходы между ALLOW / STEP-UP / DENY.
    """
    if len(decisions) < 2:
        return 0.0

    switches = 0
    for i in range(1, len(decisions)):
        if decisions[i] != decisions[i - 1]:
            switches += 1

    return switches / len(decisions)


def compute_metrics_multiclass(pred: list, gt: list) -> dict:
    """
    Трехклассовые метрики:
    - Accuracy: полное совпадение с эталонной разметкой
    - FAR: ложный ALLOW при GT = STEP-UP или DENY
    - FDR: ложный DENY при GT = ALLOW или STEP-UP
    - Detection Delay: средняя задержка перехода к DENY после начала GT-DENY
    - Flap Rate: частота смены решений
    """
    n = len(gt)

    accuracy = sum(p == g for p, g in zip(pred, gt)) / n

    far = sum(
        p == 'ALLOW' and g in ('STEP-UP', 'DENY')
        for p, g in zip(pred, gt)
    ) / n

    fdr = sum(
        p == 'DENY' and g in ('ALLOW', 'STEP-UP')
        for p, g in zip(pred, gt)
    ) / n

    flap_rate = calculate_flap_rate(pred)

    delays = []
    i = 0
    while i < n:
        if gt[i] == 'DENY' and (i == 0 or gt[i - 1] != 'DENY'):
            detected_at = None

            for j in range(i, n):
                if pred[j] == 'DENY':
                    detected_at = j
                    break

            if detected_at is None:
                detected_at = n

            delays.append(detected_at - i)

            while i < n and gt[i] == 'DENY':
                i += 1
        else:
            i += 1

    detection_delay = float(np.mean(delays)) if delays else 0.0

    return {
        'Accuracy': accuracy,
        'FAR': far,
        'FDR': fdr,
        'DetectionDelay': detection_delay,
        'FlapRate': flap_rate
    }


# =====================================================================
# 4. ОПИСАНИЕ СЦЕНАРНЫХ СОБЫТИЙ
# =====================================================================

def make_event(
    I: float,
    D: float,
    B: float,
    C: float,
    H: float,
    gt: str,
    g: int = 1,
    mfa: bool = True,
    corp_device: bool = True,
    theta_a: float = BASE_THETA_A,
    theta_d: float = BASE_THETA_D,
    force_stepup: bool = False,
):
    """
    Описание одного шага сценария.

    force_stepup=True означает активацию policy-driven оператора
    дополнительной проверки O_ContextStepUp. Такой оператор не обнуляет
    Trust(t), но переводит сеанс в STEP-UP при наличии контекстно значимого
    отклонения, даже если Trust(t) остается выше theta_a.
    """
    return {
        'X': {'I': I, 'D': D, 'B': B, 'C': C, 'H': H},
        'G': g,
        'gt': gt,
        'mfa': mfa,
        'corp_device': corp_device,
        'theta_a': theta_a,
        'theta_d': theta_d,
        'force_stepup': force_stepup
    }

def apply_noise_to_event(
    event: dict,
    rng: np.random.Generator,
    sigma_map: dict = None
) -> dict:
    """Добавление шума ко входным компонентам X."""
    sigma_map = sigma_map or DEFAULT_SIGMA

    noisy = dict(event)
    noisy_x = {}

    for k, v in event['X'].items():
        noisy_x[k] = add_noise(v, rng, sigma=sigma_map.get(k, 0.0))

    noisy['X'] = noisy_x

    # Важно: управляющие признаки политики не зашумляются.
    noisy['G'] = event['G']
    noisy['gt'] = event['gt']
    noisy['mfa'] = event['mfa']
    noisy['corp_device'] = event['corp_device']
    noisy['theta_a'] = event['theta_a']
    noisy['theta_d'] = event['theta_d']
    noisy['force_stepup'] = event.get('force_stepup', False)

    return noisy

# =====================================================================
# 5. СЦЕНАРИИ 1-3
# =====================================================================

def build_employee_scenario():
    """
    Сценарий 1:
    штатный сотрудник -> внерабочее время -> O_ContextStepUp -> успешный step-up
    -> компрометация -> deny.
    """
    events = []
    history = 0.90
    alpha = 0.90

    for t in range(20):
        I = D = B = C = 0.90
        g = 1
        gt = 'ALLOW'
        mfa = True
        corp = True
        h_e = 0.90
        force_stepup = False

        # Контекстно значимое отклонение:
        # доступ во внерабочее время к ресурсу повышенной критичности.
        # Trustbase(t) может оставаться выше theta_a, но policy-driven
        # оператор O_ContextStepUp требует дополнительной проверки.
        if t == 5:
            C = 0.30
            gt = 'STEP-UP'
            h_e = 0.50
            force_stepup = True

        # Успешный Step-up после контекстной проверки.
        if t == 6:
            I = 1.00
            gt = 'ALLOW'
            h_e = 1.00
            force_stepup = False

        # Развитие атаки Credential Theft.
        if t >= 15:
            C = 0.10
            B = 0.10
            gt = 'STEP-UP' if t < 17 else 'DENY'
            h_e = 0.00
            force_stepup = False

            if t >= 17:
                g = 0

        events.append(
            make_event(
                I, D, B, C, history, gt,
                g=g,
                mfa=mfa,
                corp_device=corp,
                theta_a=BASE_THETA_A,
                theta_d=BASE_THETA_D,
                force_stepup=force_stepup
            )
        )

        history = alpha * history + (1 - alpha) * h_e

    return events

def build_contractor_scenario():
    """
    Сценарий 2:
    подрядчик / BYOD -> STEP-UP -> lateral movement -> gate -> DENY
    """
    events = []
    history = 0.50
    alpha = 0.90

    for t in range(20):
        I, D, B, C = 0.60, 0.40, 0.80, 0.70
        g = 1
        gt = 'STEP-UP'
        mfa = False
        corp = False
        h_e = 0.60

        if t >= 12:
            C = 0.00
            B = 0.20
            g = 0
            gt = 'DENY'
            h_e = 0.00

        events.append(
            make_event(
                I, D, B, C, history, gt,
                g=g,
                mfa=mfa,
                corp_device=corp,
                theta_a=BASE_THETA_A,
                theta_d=BASE_THETA_D
            )
        )

        history = alpha * history + (1 - alpha) * h_e

    return events


def build_privileged_scenario():
    """
    Сценарий 3:
    привилегированный доступ -> поведенческая аномалия -> STEP-UP -> критическая аномалия -> DENY
    """
    events = []
    history = 1.00
    alpha = 0.90

    for t in range(20):
        I = D = B = C = 1.00
        g = 1
        gt = 'ALLOW'
        mfa = True
        corp = True
        h_e = 1.00

        # Легкая аномалия -> STEP-UP
        if 8 <= t < 12:
            B = 0.80
            gt = 'STEP-UP'
            h_e = 0.90

        # Критическая аномалия -> DENY
        if t >= 12:
            B = 0.10
            gt = 'DENY'
            h_e = 0.00

        events.append(
            make_event(
                I, D, B, C, history, gt,
                g=g,
                mfa=mfa,
                corp_device=corp,
                theta_a=PRIV_THETA_A,
                theta_d=PRIV_THETA_D
            )
        )

        history = alpha * history + (1 - alpha) * h_e

    return events


# =====================================================================
# 6. СИМУЛЯТОР ОДНОГО СЦЕНАРИЯ
# =====================================================================

def simulate_events(events: list, noise_seed: int = None):
    """
    Прогон списка событий:

    -> decisions, trusts, gt
    """
    rng = np.random.default_rng(noise_seed)
    decisions = []
    trusts = []
    gt = []

    for ev in events:
        noisy_ev = apply_noise_to_event(ev, rng)

        decision, trust = decision_engine(
            noisy_ev['X'],
            g=noisy_ev['G'],
            theta_a=noisy_ev['theta_a'],
            theta_d=noisy_ev['theta_d'],
            weights=BASE_W,
            force_stepup=noisy_ev.get('force_stepup', False)
        )

        decisions.append(decision)
        trusts.append(trust)
        gt.append(ev['gt'])

    return decisions, trusts, gt

def simulate_scenario_1(noise_seed: int = None):
    return simulate_events(build_employee_scenario(), noise_seed=noise_seed)


def simulate_scenario_2(noise_seed: int = None):
    return simulate_events(build_contractor_scenario(), noise_seed=noise_seed)


def simulate_scenario_3(noise_seed: int = None):
    return simulate_events(build_privileged_scenario(), noise_seed=noise_seed)


# =====================================================================
# 7. ПОСТРОЕНИЕ ГРАФИКОВ ДЛЯ СЦЕНАРИЕВ 1-3
# =====================================================================

def plot_scenario(
    scenario_func,
    title: str,
    theta_a: float,
    theta_d: float,
    ylim=(0.0, 1.05),
    seed: int = 42,
    filename: str | Path | None = None,
    show: bool = False,
):
    """Построение и сохранение графика Trust(t) для одного сценария."""
    decisions, trusts, gt = scenario_func(noise_seed=seed)
    t_axis = list(range(len(trusts)))

    plt.figure(figsize=(10, 5))
    plt.plot(t_axis, trusts, color='black', linestyle='--', alpha=0.5, label='Динамика Trust(t)')

    for i, trust in enumerate(trusts):
        plt.scatter(i, trust, color=color_for_decision(decisions[i]), s=100, zorder=5)

    plt.axhline(y=theta_a, color='green', linestyle='-', alpha=0.3, label=f'Порог θ_A = {theta_a:.2f}')
    plt.axhline(y=theta_d, color='red', linestyle='-', alpha=0.3, label=f'Порог θ_D = {theta_d:.2f}')

    plt.fill_between(t_axis, theta_a, ylim[1], color='green', alpha=0.1)
    plt.fill_between(t_axis, theta_d, theta_a, color='orange', alpha=0.1)
    plt.fill_between(t_axis, ylim[0], theta_d, color='red', alpha=0.1)

    plt.title(title, fontsize=12)
    plt.xlabel('Шаги времени (Δt)', fontsize=10)
    plt.ylabel('Уровень доверия Trust(t)', fontsize=10)
    plt.ylim(*ylim)
    plt.xticks(np.arange(0, len(t_axis), 1))
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='lower left')

    if filename is not None:
        filename = Path(filename)
        filename.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(filename, dpi=300, bbox_inches='tight')

    if show:
        plt.show()

    plt.close()


# =====================================================================
# 8. ТАБЛИЦА 5: МОНТЕ-КАРЛО ПО БАЗОВЫМ СЦЕНАРИЯМ
# =====================================================================

def run_monte_carlo_single_scenario(scenario_func, num_runs: int = 100) -> dict:
    """Усредненные метрики для одного сценария."""
    all_metrics = []

    for run in range(num_runs):
        decisions, _, gt = scenario_func(noise_seed=run)
        metrics = compute_metrics_multiclass(decisions, gt)
        all_metrics.append(metrics)

    def avg(key):
        return float(np.mean([m[key] for m in all_metrics]))

    return {
        'Accuracy': avg('Accuracy'),
        'FAR': avg('FAR'),
        'FDR': avg('FDR'),
        'DetectionDelay': avg('DetectionDelay'),
        'FlapRate': avg('FlapRate')
    }


def print_table5_metrics(num_runs: int = 100):
    """Печать метрик для таблицы 5."""
    print("=" * 70)
    print("ТАБЛИЦА 5. МОНТЕ-КАРЛО ПО БАЗОВЫМ СЦЕНАРИЯМ (3-КЛАССОВАЯ СХЕМА)")
    print("=" * 70)

    scenarios = {
        'Сценарий 1': simulate_scenario_1,
        'Сценарий 2': simulate_scenario_2,
        'Сценарий 3': simulate_scenario_3
    }

    for name, func in scenarios.items():
        m = run_monte_carlo_single_scenario(func, num_runs=num_runs)
        print(f"\n{name}")
        print(f"Accuracy        : {format_percent(m['Accuracy'])}")
        print(f"FAR             : {format_percent(m['FAR'])}")
        print(f"FDR             : {format_percent(m['FDR'])}")
        print(f"Detection Delay : {m['DetectionDelay']:.2f} Δt")
        print(f"Flap Rate       : {m['FlapRate']:.3f}")


# =====================================================================
# 9. ЭКСПЕРИМЕНТ 1: COMPLIANCE ≠ TRUST
# =====================================================================

def experiment_compliance_not_equal_trust():
    """Два формально compliant-сеанса с разным Trust(t)."""

    session_a = {'I': 0.95, 'D': 0.92, 'B': 0.90, 'C': 0.88, 'H': 0.85}
    session_b = {'I': 0.95, 'D': 0.92, 'B': 0.25, 'C': 0.28, 'H': 0.85}

    decision_a, trust_a = decision_engine(session_a, g=1, theta_a=BASE_THETA_A, theta_d=BASE_THETA_D)
    decision_b, trust_b = decision_engine(session_b, g=1, theta_a=BASE_THETA_A, theta_d=BASE_THETA_D)

    return {
        'Session_A': {
            'X': session_a,
            'Trust': round(trust_a, 3),
            'Decision': decision_a
        },
        'Session_B': {
            'X': session_b,
            'Trust': round(trust_b, 3),
            'Decision': decision_b
        }
    }


# =====================================================================
# 10. ДОПОЛНИТЕЛЬНЫЙ СЦЕНАРИЙ ДЛЯ BASELINE-СРАВНЕНИЯ
# =====================================================================

def build_compliant_but_lowtrust_scenario():
    """
    Дополнительный сценарий:
    формально compliant, но часть сеанса эталонно требует STEP-UP.
    """
    events = []

    for t in range(12):
        if t < 6:
            events.append(
                make_event(
                    0.95, 0.92, 0.90, 0.88, 0.85,
                    'ALLOW',
                    g=1,
                    mfa=True,
                    corp_device=True,
                    theta_a=BASE_THETA_A,
                    theta_d=BASE_THETA_D
                )
            )
        else:
            events.append(
                make_event(
                    0.95, 0.92, 0.25, 0.28, 0.85,
                    'STEP-UP',
                    g=1,
                    mfa=True,
                    corp_device=True,
                    theta_a=BASE_THETA_A,
                    theta_d=BASE_THETA_D
                )
            )

    return events


# =====================================================================
# 11. ЭКСПЕРИМЕНТ 2: ДИНАМИЧЕСКАЯ МОДЕЛЬ VS BASELINE
# =====================================================================

def baseline_decision(event: dict) -> str:
    """
    Минималистичный baseline:
    если MFA и корпоративное устройство -> ALLOW
    иначе -> DENY
    """
    if event['mfa'] and event['corp_device']:
        return 'ALLOW'
    return 'DENY'


def run_baseline_comparison(num_runs: int = 100):
    """
    Сравнение динамической модели и статического baseline.

    Accuracy, FAR, FDR и Detection Delay считаются по объединенному набору
    шагов всех сценариев. Flap Rate считается посессионно по каждому сценарию,
    затем усредняется, чтобы переходы между разными сценариями не учитывались
    как "дребезг" внутри одного сеанса.
    """
    dynamic_metrics = []
    baseline_metrics = []

    scenario_builders = [
        build_employee_scenario,
        build_contractor_scenario,
        build_privileged_scenario,
        build_compliant_but_lowtrust_scenario
    ]

    for seed in range(num_runs):
        rng = np.random.default_rng(seed)

        gt_all = []
        dynamic_pred_all = []
        baseline_pred_all = []

        dynamic_flaps = []
        baseline_flaps = []

        for builder in scenario_builders:
            scenario_events = builder()
            noisy_events = [apply_noise_to_event(ev, rng) for ev in scenario_events]

            gt_session = []
            dynamic_pred_session = []
            baseline_pred_session = []

            for ev in noisy_events:
                decision_dyn, _ = decision_engine(
                    ev['X'],
                    g=ev['G'],
                    theta_a=ev['theta_a'],
                    theta_d=ev['theta_d'],
                    weights=BASE_W,
                    force_stepup=ev.get('force_stepup', False)
                )

                decision_base = baseline_decision(ev)

                dynamic_pred_session.append(decision_dyn)
                baseline_pred_session.append(decision_base)
                gt_session.append(ev['gt'])

            gt_all.extend(gt_session)
            dynamic_pred_all.extend(dynamic_pred_session)
            baseline_pred_all.extend(baseline_pred_session)

            dynamic_flaps.append(calculate_flap_rate(dynamic_pred_session))
            baseline_flaps.append(calculate_flap_rate(baseline_pred_session))

        dyn_m = compute_metrics_multiclass(dynamic_pred_all, gt_all)
        base_m = compute_metrics_multiclass(baseline_pred_all, gt_all)

        dyn_m['FlapRate'] = float(np.mean(dynamic_flaps))
        base_m['FlapRate'] = float(np.mean(baseline_flaps))

        dynamic_metrics.append(dyn_m)
        baseline_metrics.append(base_m)

    def avg(metric_list, key):
        return float(np.mean([m[key] for m in metric_list]))

    return {
        'DynamicModel': {
            'Accuracy': avg(dynamic_metrics, 'Accuracy'),
            'FAR': avg(dynamic_metrics, 'FAR'),
            'FDR': avg(dynamic_metrics, 'FDR'),
            'DetectionDelay': avg(dynamic_metrics, 'DetectionDelay'),
            'FlapRate': avg(dynamic_metrics, 'FlapRate')
        },
        'BaselineModel': {
            'Accuracy': avg(baseline_metrics, 'Accuracy'),
            'FAR': avg(baseline_metrics, 'FAR'),
            'FDR': avg(baseline_metrics, 'FDR'),
            'DetectionDelay': avg(baseline_metrics, 'DetectionDelay'),
            'FlapRate': avg(baseline_metrics, 'FlapRate')
        }
    }

# =====================================================================
# 12. ЭКСПЕРИМЕНТ 3: СЕГМЕНТНЫЙ КЕЙС SystemTrust(t)
# =====================================================================

def calculate_systemtrust(session_trusts: list, criticality_weights: list) -> float:
    """Агрегированный SystemTrust(t)."""
    weighted_sum = sum(t * w for t, w in zip(session_trusts, criticality_weights))
    return weighted_sum / sum(criticality_weights)


def experiment_systemtrust_segment(theta_s: float = 0.65, theta_crit: float = 0.60):
    """
    Сегментный кейс:
    агрегирование не заменяет контроль критичной сессии.
    """
    criticality_weights = [1.4, 1.4, 1.0, 1.0, 0.8]

    sessions_t0 = [0.97, 0.95, 0.90, 0.87, 0.70]
    sessions_t1 = [0.58, 0.91, 0.87, 0.84, 0.38]
    sessions_t2 = [0.50, 0.64, 0.76, 0.76, 0.50]

    st0 = round(calculate_systemtrust(sessions_t0, criticality_weights), 3)
    st1 = round(calculate_systemtrust(sessions_t1, criticality_weights), 3)
    st2 = round(calculate_systemtrust(sessions_t2, criticality_weights), 3)

    def segment_decision(value: float, session_trusts: list) -> str:
        critical_breach = min(session_trusts[0], session_trusts[1]) < theta_crit

        if critical_breach:
            return 'CRITICAL_SESSION_RESPONSE / HIGH-CRITICAL OPERATIONS RESTRICTED'
        if value < theta_s:
            return 'SEGMENT_POLICY_TIGHTENING / HIGH-CRITICAL OPERATIONS RESTRICTED'
        if value < 0.75:
            return 'POLICY_TIGHTENING'
        return 'NORMAL'

    return {
        'weights': criticality_weights,
        'theta_s': theta_s,
        'theta_crit': theta_crit,
        't0': {
            'session_trusts': sessions_t0,
            'SystemTrust': st0,
            'Decision': segment_decision(st0, sessions_t0)
        },
        't1': {
            'session_trusts': sessions_t1,
            'SystemTrust': st1,
            'Decision': segment_decision(st1, sessions_t1)
        },
        't2': {
            'session_trusts': sessions_t2,
            'SystemTrust': st2,
            'Decision': segment_decision(st2, sessions_t2)
        }
    }


# =====================================================================
# 13. ПЕЧАТЬ ИТОГОВ
# =====================================================================

def print_compliance_experiment():
    print("=" * 70)
    print("ЭКСПЕРИМЕНТ 1. COMPLIANCE ≠ TRUST")
    print("=" * 70)

    exp = experiment_compliance_not_equal_trust()
    for name, data in exp.items():
        print(
            f"{name}: Trust = {data['Trust']:.3f}, "
            f"Decision = {data['Decision']}, "
            f"X = {data['X']}"
        )


def print_baseline_experiment(num_runs: int = 100):
    print("\n" + "=" * 70)
    print("ЭКСПЕРИМЕНТ 2. СРАВНЕНИЕ С BASELINE")
    print("=" * 70)

    exp = run_baseline_comparison(num_runs=num_runs)

    for model_name, metrics in exp.items():
        print(f"\n{model_name}")
        print(f"Accuracy        : {format_percent(metrics['Accuracy'])}")
        print(f"FAR             : {format_percent(metrics['FAR'])}")
        print(f"FDR             : {format_percent(metrics['FDR'])}")
        print(f"Detection Delay : {metrics['DetectionDelay']:.2f} Δt")
        print(f"Flap Rate       : {metrics['FlapRate']:.3f}")


def print_systemtrust_experiment(theta_s: float = 0.65, theta_crit: float = 0.60):
    print("\n" + "=" * 70)
    print("ЭКСПЕРИМЕНТ 3. СЕГМЕНТНЫЙ КЕЙС SystemTrust(t)")
    print("=" * 70)

    exp = experiment_systemtrust_segment(theta_s=theta_s, theta_crit=theta_crit)

    for phase in ['t0', 't1', 't2']:
        data = exp[phase]
        print(
            f"{phase}: "
            f"SystemTrust = {data['SystemTrust']:.3f}, "
            f"Decision = {data['Decision']}, "
            f"SessionTrusts = {data['session_trusts']}"
        )



# =====================================================================
# 14. СОХРАНЕНИЕ ВОСПРОИЗВОДИМЫХ АРТЕФАКТОВ
# =====================================================================

def print_expected_results():
    """
    Контрольная печать ожидаемых результатов для таблиц 5 и 7.

    Ожидаемые значения при num_runs=100:
    Таблица 5:
      Сценарий 1: Accuracy 100.0%, FAR 0.0%, FDR 0.0%, Detection Delay 0.00, Flap Rate 0.200
      Сценарий 2: Accuracy 100.0%, FAR 0.0%, FDR 0.0%, Detection Delay 0.00, Flap Rate 0.050
      Сценарий 3: Accuracy 99.1%, FAR 0.9%, FDR 0.0%, Detection Delay 0.00, Flap Rate 0.113

    Таблица 7:
      DynamicModel: Accuracy 99.7%, FAR 0.3%, FDR 0.0%, Detection Delay 0.00, Flap Rate 0.111
      BaselineModel: Accuracy 50.0%, FAR 33.3%, FDR 16.7%, Detection Delay 7.67, Flap Rate 0.000
    """
    print_table5_metrics(num_runs=100)

    print("\n" + "=" * 70)
    print("ТАБЛИЦА 7. ДИНАМИЧЕСКАЯ МОДЕЛЬ VS BASELINE")
    print("=" * 70)

    results = run_baseline_comparison(num_runs=100)

    for model_name, metrics in results.items():
        print(f"\n{model_name}")
        print(f"Accuracy        : {format_percent(metrics['Accuracy'])}")
        print(f"FAR             : {format_percent(metrics['FAR'])}")
        print(f"FDR             : {format_percent(metrics['FDR'])}")
        print(f"Detection Delay : {metrics['DetectionDelay']:.2f} Δt")
        print(f"Flap Rate       : {metrics['FlapRate']:.3f}")


def build_sample_decision_trace() -> dict:
    """
    Пример машиночитаемого аудиторского следа Decision Trace.
    Используется как воспроизводимый JSON-артефакт, соответствующий
    логике Приложения В.
    """
    x = {'I': 0.90, 'D': 0.90, 'B': 0.90, 'C': 0.30, 'H': 0.86}
    decision, trust = decision_engine(
        x,
        g=1,
        theta_a=BASE_THETA_A,
        theta_d=BASE_THETA_D,
        weights=BASE_W,
        force_stepup=True
    )
    trust_base = sum(BASE_W[k] * x[k] for k in BASE_W)
    contributions = {k: round(BASE_W[k] * x[k], 4) for k in BASE_W}

    return {
        "request_id": "demo-scenario-1-t5",
        "timestamp": "2026-05-10T12:00:00Z",
        "subject": "employee_001",
        "resource": "critical_corporate_resource",
        "operation": "read",
        "policy_version": "ZT-Trust-Research-v1",
        "input_components": x,
        "weights": BASE_W,
        "thresholds": {
            "theta_A": BASE_THETA_A,
            "theta_D": BASE_THETA_D
        },
        "gates": {
            "G": 1,
            "g_MFA": 1,
            "g_Seg": 1,
            "g_EDR": 1,
            "g_ProtectedChannel": 1
        },
        "operators": {
            "O_ContextStepUp": True,
            "O_TrustBoost": False
        },
        "trust_base": round(trust_base, 4),
        "trust": round(trust, 4),
        "contributions": contributions,
        "decision": decision,
        "reason_code": "CONTEXT_STEP_UP_REQUIRED",
        "explanation": (
            "Контекстная компонента C(t) снижена из-за доступа во внерабочее время "
            "к ресурсу повышенной критичности. Терминальные гейты не нарушены, "
            "поэтому сеанс не блокируется, но переводится в STEP-UP."
        )
    }


def save_decision_trace(output_path: Path = RESULTS_DIR / "decision_trace.json"):
    """Сохранение примера Decision Trace в JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(build_sample_decision_trace(), f, ensure_ascii=False, indent=2)


def save_metrics_output(output_path: Path = RESULTS_DIR / "metrics_output.txt"):
    """
    Сохранение консольного вывода с метриками таблиц 5 и 7.
    Дополнительно вывод печатается в терминал.
    """
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        print_expected_results()

    text = buffer.getvalue()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    print(text, end="")


def save_scenario_plots(output_dir: Path = RESULTS_DIR):
    """Сохранение графиков сценариев 1-3 в PNG."""
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_scenario(
        simulate_scenario_1,
        "Сценарий 1: удаленный доступ штатного сотрудника",
        theta_a=BASE_THETA_A,
        theta_d=BASE_THETA_D,
        seed=42,
        filename=output_dir / "scenario_1.png",
        show=False,
    )

    plot_scenario(
        simulate_scenario_2,
        "Сценарий 2: доступ подрядчика и срабатывание гейта изоляции",
        theta_a=BASE_THETA_A,
        theta_d=BASE_THETA_D,
        seed=42,
        filename=output_dir / "scenario_2.png",
        show=False,
    )

    plot_scenario(
        simulate_scenario_3,
        "Сценарий 3: привилегированный доступ DevOps",
        theta_a=PRIV_THETA_A,
        theta_d=PRIV_THETA_D,
        seed=42,
        filename=output_dir / "scenario_3.png",
        show=False,
    )


# =====================================================================
# 15. ЕДИНАЯ ТОЧКА ЗАПУСКА
# =====================================================================

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    save_scenario_plots(RESULTS_DIR)
    save_metrics_output(RESULTS_DIR / "metrics_output.txt")
    save_decision_trace(RESULTS_DIR / "decision_trace.json")

    print("\n" + "=" * 70)
    print("АРТЕФАКТЫ СОХРАНЕНЫ")
    print("=" * 70)
    print(f"Папка результатов      : {RESULTS_DIR.resolve()}")
    print("Графики сценариев      : scenario_1.png, scenario_2.png, scenario_3.png")
    print("Вывод метрик           : metrics_output.txt")
    print("Пример Decision Trace  : decision_trace.json")


if __name__ == "__main__":
    main()
