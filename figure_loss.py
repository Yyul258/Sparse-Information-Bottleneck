import matplotlib.pyplot as plt

# Data
lambdas = [0.0001, 0.0005, 0.001, 0.005, 0.01]
nonzero = [6423, 3881, 1464, 440, 244]
sparsity = [77.3679, 86.3249, 94.8414, 98.4496, 99.1402]

fig, ax1 = plt.subplots(figsize=(7,5))

# -------- Left y-axis --------
ax1.plot(
    lambdas,
    nonzero,
    marker='o',
    markersize=7,
    linewidth=2,
    color='tab:blue',
    label='Selected Genes'
)

ax1.set_xscale('log')

ax1.set_xlabel('L1 Regularization Coefficient (λ)', fontsize=12)
ax1.set_ylabel('Number of Selected Genes', fontsize=12)

# 坐标轴全部黑色
ax1.tick_params(axis='both', colors='black')
ax1.spines['left'].set_color('black')
ax1.spines['bottom'].set_color('black')
ax1.spines['top'].set_color('black')
ax1.spines['right'].set_color('black')

# -------- Right y-axis --------
ax2 = ax1.twinx()

ax2.plot(
    lambdas,
    sparsity,
    marker='s',
    markersize=7,
    linewidth=2,
    color='tab:red',
    label='Sparsity'
)

ax2.set_ylabel('Sparsity (%)', fontsize=12)

ax2.tick_params(axis='y', colors='black')
ax2.spines['right'].set_color('black')

# -------- Legend --------
lines = ax1.get_lines() + ax2.get_lines()
labels = [line.get_label() for line in lines]

ax1.legend(
    lines,
    labels,
    loc='center right',
    frameon=True
)

plt.title('Effect of L1 Regularization on Gene Selection', fontsize=14)

plt.grid(True, linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig("lambda_sparsity.png", dpi=300)
plt.show()