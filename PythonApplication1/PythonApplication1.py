import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from block2_variants import NAME_A, NAME_B, A, B, X_LABEL, Y_LABEL, regression_data

os.makedirs("graphics", exist_ok=True)
ALPHA = 0.05


def decide(p, alpha=ALPHA):
    return "p < α → H₀ відхиляємо" if p < alpha else "p ≥ α → немає підстав відхиляти H₀"


def chi2_test(edges, obs, mean, std, n_params=2):
    cdf = stats.norm.cdf(edges, mean, std)
    cdf[0], cdf[-1] = 0, 1
    p = np.diff(cdf)
    exp = obs.sum() * p
    chi = np.sum((obs - exp) ** 2 / exp)
    df = len(obs) - 1 - n_params
    return p, exp, chi, df, stats.chi2.ppf(1 - ALPHA, df), stats.chi2.sf(chi, df)


print("Блок 1. Критерій Пірсона χ², H₀: X ~ N(112.5; 21.4²), α = 0.05")
edges = np.array([60, 75, 90, 105, 120, 135, 150, 165, 180], dtype=float)
obs = np.array([8, 22, 44, 52, 40, 20, 10, 4])
p, exp, chi, df, crit, pv = chi2_test(edges, obs, 112.5, 21.4)
print(f"{'інтервал':>11} {'Oi':>4} {'pi':>8} {'Ei':>8} {'(Oi-Ei)²/Ei':>12}")
for i in range(len(obs)):
    print(f"{f'[{edges[i]:.0f}; {edges[i + 1]:.0f})':>11} {obs[i]:>4} {p[i]:>8.4f} {exp[i]:>8.3f} "
          f"{(obs[i] - exp[i]) ** 2 / exp[i]:>12.4f}")
print(f"χ²спост = {chi:.4f}, df = {df}, χ²крит = {crit:.4f}, p-value = {pv:.4f}: {decide(pv)}")
obs7 = np.append(obs[:6], obs[6:].sum())
edges7 = np.delete(edges, 7)
_, exp7, chi7, df7, crit7, pv7 = chi2_test(edges7, obs7, 112.5, 21.4)
print(f"Перевірка з об'єднанням двох останніх інтервалів (E8 < 5): χ² = {chi7:.4f}, df = {df7}, "
      f"χ²крит = {crit7:.4f}, p-value = {pv7:.4f}")

print(f"\nБлок 2. Варіант 2: {NAME_A} vs {NAME_B}, H₀: μ₁ = μ₂, α = 0.05")
t, pt = stats.ttest_ind_from_stats(A["mean"], A["std"], A["n"], B["mean"], B["std"], B["n"])
sp = np.sqrt(((A["n"] - 1) * A["std"] ** 2 + (B["n"] - 1) * B["std"] ** 2) / (A["n"] + B["n"] - 2))
d = (A["mean"] - B["mean"]) / sp
t_crit = stats.t.ppf(1 - ALPHA / 2, A["n"] + B["n"] - 2)
print(f"Sp = {sp:.4f}, tспост = {t:.4f}, tкрит = ±{t_crit:.4f}, p-value = {pt:.3e}: {decide(pt)}")
print(f"Cohen's d = {d:.4f}")
x, y = regression_data()
reg = stats.linregress(x, y)
print(f"Регресія ({len(x)} точок): ŷ = {reg.intercept:.4f} + {reg.slope:.6f}·x")
print(f"r = {reg.rvalue:.4f}, R² = {reg.rvalue ** 2:.4f}, p-value(β₁) = {reg.pvalue:.3e}")

plt.figure(figsize=(8, 4.5))
plt.scatter(x, y, s=18, label="спостереження")
xx = np.linspace(x.min(), x.max(), 100)
plt.plot(xx, reg.intercept + reg.slope * xx, color="red",
         label=f"ŷ = {reg.intercept:.3f} + {reg.slope:.4f}x, R² = {reg.rvalue ** 2:.3f}")
plt.xlabel(X_LABEL)
plt.ylabel(Y_LABEL)
plt.title("Блок 2. Регресійна пряма")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("graphics/block2_regression.png", dpi=150)

print("\nБлок 3. Множинна регресія Y = β₀ + β₁X₁ + β₂X₂, n = 100")
np.random.seed(42)
n = 100
x1 = np.random.uniform(20, 90, n)
x2 = np.random.uniform(5, 50, n)
y3 = 10 + 0.5 * x1 + 1.2 * x2 + np.random.normal(0, 4, n)
X = np.column_stack([np.ones(n), x1, x2])
beta = np.linalg.lstsq(X, y3, rcond=None)[0]
y_hat = X @ beta
res = y3 - y_hat
k = 2
ss_tot = np.sum((y3 - y3.mean()) ** 2)
ss_res = np.sum(res ** 2)
ss_reg = ss_tot - ss_res
r2 = 1 - ss_res / ss_tot
r2_adj = 1 - (1 - r2) * (n - 1) / (n - k - 1)
F = (ss_reg / k) / (ss_res / (n - k - 1))
pF = stats.f.sf(F, k, n - k - 1)
print(f"β₀ = {beta[0]:.4f}, β₁ = {beta[1]:.4f}, β₂ = {beta[2]:.4f}")
print(f"R² = {r2:.4f}, R²_adj = {r2_adj:.4f}")
print("ANOVA:")
print(f"  регресія: SS = {ss_reg:.2f}, df = {k}, MS = {ss_reg / k:.2f}")
print(f"  залишки:  SS = {ss_res:.2f}, df = {n - k - 1}, MS = {ss_res / (n - k - 1):.2f}")
print(f"  F = {F:.2f}, Fкрит = {stats.f.ppf(0.95, k, n - k - 1):.4f}, p-value = {pF:.3e}: {decide(pF)}")
print(f"Залишки: середнє = {res.mean():.4f}, S = {res.std(ddof=k + 1):.4f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].scatter(y_hat, y3, s=18, label="спостереження")
lim = [min(y3.min(), y_hat.min()), max(y3.max(), y_hat.max())]
ax[0].plot(lim, lim, color="red", label="Y = Ŷ")
ax[0].set_xlabel("Прогноз Ŷ, мс")
ax[0].set_ylabel("Спостереження Y, мс")
ax[0].set_title("Y vs Ŷ")
ax[0].legend()
ax[1].scatter(y_hat, res, s=18, color="green", label="залишки εᵢ")
ax[1].axhline(0, color="red", ls="--", label="ε = 0")
ax[1].set_xlabel("Прогноз Ŷ, мс")
ax[1].set_ylabel("Залишок εᵢ = yᵢ − ŷᵢ, мс")
ax[1].set_title("Залишки")
ax[1].legend()
fig.suptitle(f"Блок 3. Множинна регресія, R² = {r2:.3f}")
fig.tight_layout()
fig.savefig("graphics/block3_multiple.png", dpi=150)

print("\nБлок 4. Варіант 4: RAM = β₀ + β₁·Users, n = 50")
np.random.seed(42)
users = np.random.uniform(500, 8000, 50)
ram = 512 + 0.35 * users + np.random.normal(0, 150, 50)
r4 = stats.linregress(users, ram)
print(f"RAM = {r4.intercept:.4f} + {r4.slope:.6f}·Users")
print(f"r = {r4.rvalue:.4f}, R² = {r4.rvalue ** 2:.4f}, p-value(β₁) = {r4.pvalue:.3e}")
print(f"Прогноз для 10000 користувачів: {r4.intercept + r4.slope * 10000:.2f} МБ")
plt.show()
