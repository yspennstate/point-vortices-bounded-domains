"""Point vortices in a dimpled domain: the figures of the paper.

The domain is the image of the unit disc under f(w) = w + c w^2, so the Green
function is explicit:  G(f(w), f(w')) = log|1 - w conj(w')| - log|w - w'|.
Run:  python figures.py            (writes fig_*.pdf and numbers.txt)
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

C = 0.35
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 9,
                     'axes.linewidth': 0.6, 'lines.linewidth': 0.9, 'pdf.fonttype': 42})
rng = np.random.default_rng(20261227)
STYLES = [('black', '-'), ('black', '--'), ('0.55', '-')]
OUT = []


def f(w):
    return w + C * w * w


def df(w):
    return 1 + 2 * C * w


def finv(z):
    return (-1 + np.sqrt(1 + 4 * C * z + 0j)) / (2 * C)


# ---------------------------------------------------------------- boundary
TH = np.linspace(0, 2 * np.pi, 4001)[:-1]
BD = f(np.exp(1j * TH))


def curve(th):
    """Point, first, second and third derivative of the boundary at angle th."""
    e1, e2 = np.exp(1j * th), np.exp(2j * th)
    return (e1 + C * e2, 1j * e1 + 2j * C * e2, -e1 - 4 * C * e2, -1j * e1 - 8j * C * e2)


def foot(z):
    """Angle of the nearest boundary point of z (scalar)."""
    th = TH[np.argmin(np.abs(BD - z))]
    for _ in range(30):
        g, g1, g2, _ = curve(th)
        h = ((g - z) * np.conj(g1)).real
        h1 = abs(g1) ** 2 + ((g - z) * np.conj(g2)).real
        step = h / h1
        th -= step
        if abs(step) < 1e-14:
            break
    return th


def frame(z):
    """d, inward normal, unit tangent, curvature and its arclength derivative."""
    th = foot(z)
    g, g1, g2, g3 = curve(th)
    v = abs(g1)
    t = g1 / v
    n = 1j * t
    num = (np.conj(g1) * g2).imag
    kap = num / v ** 3
    dnum = (np.conj(g1) * g3).imag
    dv = (np.conj(g1) * g2).real / v
    dkap = (dnum / v ** 3 - 3 * num * dv / v ** 4) / v
    return abs(z - g), n, t, kap, dkap


def grad_q(z, corrected=True):
    d, n, t, kap, dkap = frame(z)
    if not corrected:
        return n + 0j, d
    return (1 - kap * d) * n - 0.5 * d * d * dkap * t / (1 - kap * d), d


# ---------------------------------------------------------------- dynamics
def grad_G(w, v):
    """Gradient in w of the disc Green function, as a complex number."""
    return -(w - v) / abs(w - v) ** 2 - v / (1 - v * np.conj(w))


def rhs(t, y, a):
    n = len(a)
    w = y[:n] + 1j * y[n:]
    out = np.empty(n, complex)
    for i in range(n):
        s = 0j
        for j in range(n):
            if j != i:
                s += a[j] * grad_G(w[i], w[j])
        gradB = -2 * w[i] / (1 - abs(w[i]) ** 2) + np.conj(2 * C / df(w[i]))
        s += 0.5 * a[i] * gradB
        out[i] = 1j * s / abs(df(w[i])) ** 2
    return np.concatenate([out.real, out.imag])


def energy(w, a):
    e = 0.0
    for i in range(len(a)):
        e += 0.5 * a[i] ** 2 * (np.log(1 - abs(w[i]) ** 2) + np.log(abs(df(w[i]))))
        for j in range(i + 1, len(a)):
            e += a[i] * a[j] * (np.log(abs(1 - w[i] * np.conj(w[j]))) - np.log(abs(w[i] - w[j])))
    return e


def run(a, w0, T, npts=1500):
    y0 = np.concatenate([w0.real, w0.imag])
    ts = np.linspace(0, T, npts)
    sol = solve_ivp(rhs, (0, T), y0, args=(a,), method='DOP853', rtol=1e-10, atol=1e-12, t_eval=ts)
    n = len(a)
    w = sol.y[:n] + 1j * sol.y[n:]
    z = f(w)
    d = np.min(np.abs(z[:, :, None] - BD[None, None, :]), axis=2)
    pair = np.min([np.abs(z[i] - z[j]) for i in range(n) for j in range(i + 1, n)], axis=0)
    H = np.array([energy(w[:, k], a) for k in range(w.shape[1])])
    return sol.t, z, d, pair, H, sol.status


def start(n, rmax=0.93, sep=0.08):
    while True:
        w = np.sqrt(rng.uniform(0, rmax ** 2, n)) * np.exp(2j * np.pi * rng.uniform(0, 1, n))
        if all(abs(w[i] - w[j]) > sep for i in range(n) for j in range(i + 1, n)):
            return w


def save(fig, name):
    fig.savefig(name + '.pdf', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def domain_axes():
    fig, ax = plt.subplots(figsize=(2.7, 2.6))
    b = np.append(BD, BD[0])
    ax.plot(b.real, b.imag, color='black', lw=1.1)
    ax.set_aspect('equal')
    ax.axis('off')
    return fig, ax


# ---------------------------------------------------------------- 1, 2 the domain and q
def fig_domain():
    xs = np.linspace(-0.75, 1.4, 260)
    ys = np.linspace(-1.2, 1.2, 280)
    Q = np.full((len(ys), len(xs)), np.nan)
    for i, yy in enumerate(ys):
        for j, xx in enumerate(xs):
            z = xx + 1j * yy
            if abs(finv(z)) < 1:
                d, n, t, kap, _ = frame(z)
                if d < 0.3 and kap * d < 0.9:
                    Q[i, j] = d - 0.5 * kap * d * d
    fig, ax = domain_axes()
    ax.contour(xs, ys, Q, levels=[0.03, 0.08, 0.14, 0.2], colors='0.35', linewidths=0.6)
    save(fig, 'fig_levels')
    fig, ax = domain_axes()
    for d in (0.05, 0.16):
        for th in np.linspace(0, 2 * np.pi, 30, endpoint=False):
            g, g1, _, _ = curve(th)
            p = g + d * 1j * g1 / abs(g1)
            gq, _ = grad_q(p)
            W = 1j * gq
            ax.annotate('', xy=(p.real + 0.15 * W.real, p.imag + 0.15 * W.imag), xytext=(p.real, p.imag),
                        arrowprops=dict(arrowstyle='-|>', lw=0.6, color='black', mutation_scale=6))
    save(fig, 'fig_field')


# ---------------------------------------------------------------- 3..8 trajectories
def fig_case(tag, a, w0, T):
    t, z, d, pair, H, status = run(a, w0, T, 3000)
    fig, ax = domain_axes()
    for i, (col, ls) in enumerate(STYLES[:len(a)]):
        m = t <= min(T, T / 6)
        ax.plot(z[i, m].real, z[i, m].imag, color=col, ls=ls, lw=0.7)
        ax.plot(z[i, 0].real, z[i, 0].imag, 'o', color=col, ms=3)
    save(fig, 'fig_traj_' + tag)
    fig, ax = plt.subplots(figsize=(2.8, 2.2))
    ax.semilogy(t, d.min(axis=0), color='black', lw=0.7, label='distance to boundary')
    ax.semilogy(t, pair, color='0.55', lw=0.7, ls='--', label='mutual distance')
    ax.set_xlabel('$t$')
    ax.set_ylabel('smallest distance')
    ax.legend(frameon=False, fontsize=7, loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2)
    save(fig, 'fig_dist_' + tag)
    drift = np.max(np.abs(H - H[0])) / max(1, abs(H[0]))
    OUT.append('%s a=%s T=%g status=%d min_boundary=%.3e min_pair=%.3e energy_drift=%.2e'
               % (tag, list(a), T, status, d.min(), pair.min(), drift))


# ---------------------------------------------------------------- 9, 10 many runs
def fig_many():
    res = {}
    for tag, a in (('same', np.array([1.0, 0.7, 1.3])), ('mixed', np.array([1.0, 1.0, -0.8]))):
        mb, mp, drift = [], [], []
        for k in range(150):
            t, z, d, pair, H, status = run(a, start(3), 8.0, 500)
            mb.append(d.min())
            mp.append(pair.min())
            drift.append(np.max(np.abs(H - H[0])) / max(1, abs(H[0])))
        res[tag] = (np.array(mb), np.array(mp), np.array(drift))
        OUT.append('many %s runs=150 min_boundary=%.3e min_pair=%.3e worst_energy_drift=%.2e'
                   % (tag, min(mb), min(mp), max(drift)))
    for idx, name, lab in ((0, 'fig_hist_boundary', 'smallest distance to the boundary'),
                           (1, 'fig_hist_pair', 'smallest mutual distance')):
        fig, ax = plt.subplots(figsize=(2.8, 2.2))
        lo = min(res[k][idx].min() for k in res)
        hi = max(res[k][idx].max() for k in res)
        bins = np.logspace(np.log10(lo), np.log10(hi), 24)
        ax.hist(res['same'][idx], bins=bins, histtype='step', color='black', label='same sign')
        ax.hist(res['mixed'][idx], bins=bins, histtype='step', color='0.55', ls='--', label='mixed signs')
        ax.set_xscale('log')
        ax.set_xlabel(lab)
        ax.set_ylabel('runs')
        ax.legend(frameon=False, fontsize=7)
        save(fig, name)


# ---------------------------------------------------------------- 11, 12 the estimate
def D_G(p, q, corrected):
    wp, wq = finv(p), finv(q)
    gp, dp = grad_q(p, corrected)
    gq, dq = grad_q(q, corrected)
    Wp, Wq = 1j * gp, 1j * gq
    G1 = grad_G(wp, wq) / np.conj(df(wp))
    G2 = grad_G(wq, wp) / np.conj(df(wq))
    val = (np.conj(Wp) * G1).real + (np.conj(Wq) * G2).real
    return abs(val) / (dp + dq)


def fig_estimate():
    seps = np.logspace(-6, -1, 26)
    ds = np.logspace(-4, -1, 22)
    ths = np.linspace(0, 2 * np.pi, 60, endpoint=False) + 0.013

    def pair_at(th, d, s, phi):
        g, g1, _, _ = curve(th)
        p = g + d * 1j * g1 / abs(g1)
        return p, p + s * np.exp(1j * phi)

    def worst(d, s, corrected):
        m = 0.0
        for th in ths:
            for phi in (0.0, 0.8, 1.6, 2.4, 3.9, 5.1):
                p, q = pair_at(th, d, s, phi)
                if abs(finv(q)) < 1 - 1e-9 and frame(q)[0] > 0.2 * d:
                    m = max(m, D_G(p, q, corrected))
        return m

    good = [max(worst(d, s, True) for d in (1e-3, 1e-2, 0.08)) for s in seps]
    OUT.append('estimate corrected over separations: min %.3f max %.3f' % (min(good), max(good)))
    bad = [max(worst(d, s, False) for d in (1e-3, 1e-2, 0.08)) for s in seps]
    fig, ax = plt.subplots(figsize=(2.8, 2.2))
    ax.loglog(seps, good, color='black', label='with $q$')
    ax.loglog(seps, bad, color='0.55', ls='--', label='with $d$')
    ax.set_xlabel("$|p-p'|$")
    ax.set_ylabel("largest ratio")
    ax.legend(frameon=False, fontsize=7)
    save(fig, 'fig_ratio_sep')
    g2 = [max(worst(d, s, True) for s in (0.3 * d, 1e-5)) for d in ds]
    b2 = [max(worst(d, s, False) for s in (0.3 * d, 1e-5)) for d in ds]
    fig, ax = plt.subplots(figsize=(2.8, 2.2))
    ax.loglog(ds, g2, color='black', label='with $q$')
    ax.loglog(ds, b2, color='0.55', ls='--', label='with $d$')
    ax.set_xlabel('$d$')
    ax.set_ylabel("largest ratio")
    ax.legend(frameon=False, fontsize=7)
    save(fig, 'fig_ratio_d')
    OUT.append('estimate over d: q max %.3f at d=1e-4 %.3f; d-field at d=1e-4 %.3e, at d=0.1 %.3e'
               % (max(g2), g2[0], b2[0], b2[-1]))


if __name__ == '__main__':
    fig_domain()
    fig_case('same', np.array([1.0, 0.7, 1.3]), finv(np.array([0.9 + 0.3j, -0.2 - 0.6j, 0.1 + 0.55j])), 60.0)
    fig_case('mixed', np.array([1.0, 1.0, -0.8]), finv(np.array([0.7 + 0.45j, 0.55 - 0.5j, -0.2 + 0.1j])), 60.0)
    fig_case('dipole', np.array([1.0, -1.0]), finv(np.array([0.2 + 0.12j, 0.2 - 0.12j])), 30.0)
    fig_many()
    fig_estimate()
    open('numbers.txt', 'w').write('\n'.join(OUT) + '\n')
    print('\n'.join(OUT))
