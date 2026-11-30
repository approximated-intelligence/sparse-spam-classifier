def _quantile_sorted(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    idx = min(len(vals) - 1, max(0, int(round(q * (len(vals) - 1)))))
    return float(vals[idx])


def format_cm_line(y_true, p_spam, threshold: float = 0.5) -> str:
    tp = sum((1 for yt, ps in zip(y_true, p_spam) if ps >= threshold and yt == 1))
    tn = sum((1 for yt, ps in zip(y_true, p_spam) if ps < threshold and yt == 0))
    fp = sum((1 for yt, ps in zip(y_true, p_spam) if ps >= threshold and yt == 0))
    fn = sum((1 for yt, ps in zip(y_true, p_spam) if ps < threshold and yt == 1))
    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / (tp + fp) if tp + fp > 0 else 0.0
    rec = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    fpr = fp / (fp + tn) if fp + tn > 0 else 0.0
    return f"th={threshold:4.2f} acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f} fpr={fpr:.4f} | CM[TP={tp} FP={fp} TN={tn} FN={fn}]"


def format_margin_summary(y_true, margins) -> str:
    hm = sorted((float(m) for y, m in zip(y_true, margins) if int(y) == 0))
    sm = sorted((float(m) for y, m in zip(y_true, margins) if int(y) == 1))
    q = _quantile_sorted
    return f"ham_m[p50={q(hm, 0.5):+.2f} p99={q(hm, 0.99):+.2f} p99.9={q(hm, 0.999):+.2f} max={q(hm, 1.0):+.2f}] spam_m[p01={q(sm, 0.01):+.2f} p05={q(sm, 0.05):+.2f} p50={q(sm, 0.5):+.2f}]"


def format_margin_tails(y_true, margins) -> list[str]:
    hm = sorted((float(m) for y, m in zip(y_true, margins) if int(y) == 0))
    sm = sorted((float(m) for y, m in zip(y_true, margins) if int(y) == 1))
    q = _quantile_sorted
    lines: list[str] = []
    if hm:
        lines.append(
            f"Ham  (n={len(hm)}): p50={q(hm, 0.5):+.2f} p95={q(hm, 0.95):+.2f} p99={q(hm, 0.99):+.2f} p99.9={q(hm, 0.999):+.2f} max={q(hm, 1.0):+.2f}"
        )
    if sm:
        lines.append(
            f"Spam (n={len(sm)}): min={q(sm, 0.0):+.2f} p0.1={q(sm, 0.001):+.2f} p01={q(sm, 0.01):+.2f} p05={q(sm, 0.05):+.2f} p50={q(sm, 0.5):+.2f}"
        )
    return lines
