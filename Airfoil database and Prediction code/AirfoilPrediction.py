import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

# Clean academic plot styling
plt.rcParams['font.family'] = 'serif'
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['axes.titlesize'] = 11

# =====================================================================
# 1. NACA 4-Digit Coordinate Generator (Figure 1)
# =====================================================================
def naca4_coordinates(m, p, t, n_points=100):
    """Generates upper and lower (x, y) surface coordinates for a NACA 4-digit airfoil."""
    m_dec, p_dec, t_dec = m / 100.0, p / 10.0, t / 100.0
    beta = np.linspace(0, np.pi, n_points)
    x = 0.5 * (1.0 - np.cos(beta))

    yt = 5 * t_dec * (0.2969*np.sqrt(x) - 0.1260*x - 0.3516*x**2 + 0.2843*x**3 - 0.1015*x**4)
    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)

    if m_dec > 0 and p_dec > 0:
        idx1 = x < p_dec
        idx2 = ~idx1
        yc[idx1] = (m_dec / p_dec**2) * (2 * p_dec * x[idx1] - x[idx1]**2)
        yc[idx2] = (m_dec / (1 - p_dec)**2) * ((1 - 2*p_dec) + 2*p_dec*x[idx2] - x[idx2]**2)
        dyc_dx[idx1] = (2 * m_dec / p_dec**2) * (p_dec - x[idx1])
        dyc_dx[idx2] = (2 * m_dec / (1 - p_dec)**2) * (p_dec - x[idx2])

    theta = np.arctan(dyc_dx)
    xu, yu = x - yt * np.sin(theta), yc + yt * np.cos(theta)
    xl, yl = x + yt * np.sin(theta), yc - yt * np.cos(theta)
    return xu, yu, xl, yl, x, yc

def plot_figure1_geometries():
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))

    for t, col in [(6, 'tab:blue'), (12, 'tab:orange'), (18, 'tab:green'), (21, 'tab:red')]:
        xu, yu, xl, yl, _, _ = naca4_coordinates(0, 0, t)
        axes[0].plot(xu, yu, color=col, lw=1.8, label=f'NACA 00{t:02d} ($t/c={t}\\%$)')
        axes[0].plot(xl, yl, color=col, lw=1.8)
    axes[0].set_title('(a) Symmetric Series: Thickness Variation ($m=0\\%$)')
    axes[0].set_xlabel('Normalized Chord ($x/c$)')
    axes[0].set_ylabel('$y/c$')
    axes[0].set_aspect('equal')
    axes[0].set_ylim(-0.15, 0.18)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc='upper right', fontsize=8.5)

    for m, p, col in [(0, 0, 'tab:blue'), (2, 4, 'tab:purple'), (4, 4, 'tab:orange'), (6, 4, 'tab:red')]:
        xu, yu, xl, yl, x, yc = naca4_coordinates(m, p, 12)
        axes[1].plot(xu, yu, color=col, lw=1.8, label=f'NACA {m}{p}12 ($m={m}\\%$)')
        axes[1].plot(xl, yl, color=col, lw=1.8)
        axes[1].plot(x, yc, color=col, ls='--', lw=1.0, alpha=0.7)
    axes[1].set_title('(b) Cambered Series: Mean Camber Line Shift ($t/c=12\\%$)')
    axes[1].set_xlabel('Normalized Chord ($x/c$)')
    axes[1].set_ylabel('$y/c$')
    axes[1].set_aspect('equal')
    axes[1].set_ylim(-0.15, 0.18)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc='upper right', fontsize=8.5)

    plt.tight_layout()
    plt.savefig('fig1_airfoil_profiles.png', dpi=300)
    plt.close()
    print("[+] Saved Figure 1: 'fig1_airfoil_profiles.png'")

# =====================================================================
# 2. Configurable FCNN & ResNet-FCNN Models (Tables 2 & 3)
# =====================================================================
class FlexibleFCNN(nn.Module):
    def __init__(self, input_dim=5, hidden_dims=[64, 128, 64], act_name='relu', use_bn=True, dropout_p=0.0):
        super().__init__()
        acts = {'relu': nn.ReLU(), 'tanh': nn.Tanh(), 'sigmoid': nn.Sigmoid()}
        layers = []
        in_d = input_dim
        for h_d in hidden_dims:
            layers.append(nn.Linear(in_d, h_d))
            if use_bn:
                layers.append(nn.BatchNorm1d(h_d))
            layers.append(acts[act_name])
            if dropout_p > 0:
                layers.append(nn.Dropout(dropout_p))
            in_d = h_d
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)

        # He Initialization for ReLU layers
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                if act_name == 'relu':
                    nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                else:
                    nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.net(x)

class ResNetFCNN(nn.Module):
    """Deep Residual MLP implementing y = x + F(x)."""
    def __init__(self, input_dim=5, width=128):
        super().__init__()
        self.input_layer = nn.Sequential(nn.Linear(input_dim, width), nn.BatchNorm1d(width), nn.ReLU())
        self.block1 = nn.Sequential(
            nn.Linear(width, width), nn.BatchNorm1d(width), nn.ReLU(),
            nn.Linear(width, width), nn.BatchNorm1d(width)
        )
        self.block2 = nn.Sequential(
            nn.Linear(width, width), nn.BatchNorm1d(width), nn.ReLU(),
            nn.Linear(width, width), nn.BatchNorm1d(width)
        )
        self.relu = nn.ReLU()
        self.head = nn.Linear(width, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        h = self.input_layer(x)
        h = self.relu(h + self.block1(h))
        h = self.relu(h + self.block2(h))
        return self.head(h)

# =====================================================================
# 3. Appendix Figure Generators (Figures 5, 6, and 7)
# =====================================================================
def plot_figure5_0012_4412(model, scaler, df):
    re_target = 500000.0
    aoa_grid = np.linspace(-10, 14, 150)

    plt.figure(figsize=(7.5, 4.8))
    for name, m, p, th, col in [('NACA 0012', 0.0, 0.0, 12.0, 'tab:blue'),
                                ('NACA 4412', 4.0, 4.0, 12.0, 'tab:orange')]:
        X_grid = np.column_stack([
            np.full_like(aoa_grid, m), np.full_like(aoa_grid, p),
            np.full_like(aoa_grid, th), np.full_like(aoa_grid, re_target), aoa_grid
        ])
        model.eval()
        with torch.no_grad():
            cd_pred = model(torch.tensor(scaler.transform(X_grid), dtype=torch.float32)).numpy()
        plt.plot(aoa_grid, cd_pred, color=col, lw=2.4, label=f'{name} (FCNN Surrogate)')

        mask = (df['max_camber'] == m) & (df['camber_pos'] == p) & (df['thickness'] == th) & \
               (df['Reynolds'] == re_target) & (df['alpha'].between(-10, 14))
        if mask.any():
            plt.scatter(df.loc[mask, 'alpha'], df.loc[mask, 'Cd'], color=col,
                        edgecolors='k', s=32, alpha=0.75, label=f'{name} (Database Truth)')

    plt.xlabel('Angle of Attack $\\alpha$ (deg)')
    plt.ylabel('Drag Coefficient ($C_d$)')
    plt.title('Surrogate Drag Polar Verification: NACA 0012 vs. NACA 4412 ($Re = 5\\times 10^5$)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('fig5_naca0012_4412_polars.png', dpi=300)
    plt.close()
    print("[+] Saved Figure 5: 'fig5_naca0012_4412_polars.png'")

def plot_figure6_full_atlas(model, scaler, df):
    airfoils = [
        ('NACA 0006', 0.0, 0.0, 6.0),  ('NACA 0009', 0.0, 0.0, 9.0),  ('NACA 0012', 0.0, 0.0, 12.0),
        ('NACA 0015', 0.0, 0.0, 15.0), ('NACA 0018', 0.0, 0.0, 18.0), ('NACA 0021', 0.0, 0.0, 21.0),
        ('NACA 2412', 2.0, 4.0, 12.0), ('NACA 2415', 2.0, 4.0, 15.0), ('NACA 4412', 4.0, 4.0, 12.0),
        ('NACA 4415', 4.0, 4.0, 15.0), ('NACA 4418', 4.0, 4.0, 18.0), ('NACA 6412', 6.0, 4.0, 12.0),
    ]
    re_target = 500000.0
    aoa_grid = np.linspace(-10, 14, 120)

    fig, axes = plt.subplots(4, 3, figsize=(13, 12), sharex=True)
    axes = axes.flatten()
    model.eval()

    for idx, (name, m, p, th) in enumerate(airfoils):
        ax = axes[idx]
        X_grid = np.column_stack([
            np.full_like(aoa_grid, m), np.full_like(aoa_grid, p),
            np.full_like(aoa_grid, th), np.full_like(aoa_grid, re_target), aoa_grid
        ])
        with torch.no_grad():
            cd_pred = model(torch.tensor(scaler.transform(X_grid), dtype=torch.float32)).numpy()

        ax.plot(aoa_grid, cd_pred, color='tab:blue', lw=2.0, label='FCNN')
        mask = (df['max_camber'] == m) & (df['camber_pos'] == p) & (df['thickness'] == th) & \
               (df['Reynolds'] == re_target) & (df['alpha'].between(-10, 14))
        if mask.any():
            ax.scatter(df.loc[mask, 'alpha'], df.loc[mask, 'Cd'], color='tab:orange',
                       edgecolors='k', s=18, alpha=0.8, label='DB Truth')

        ax.set_title(name, fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)
        if idx % 3 == 0:
            ax.set_ylabel('$C_d$')
        if idx >= 9:
            ax.set_xlabel('$\\alpha$ (deg)')
        if idx == 0:
            ax.legend(fontsize=8, loc='upper center')

    fig.suptitle('Full 12-Airfoil Drag Polar Atlas ($Re = 5\\times 10^5$)', fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig('fig6_full_12_airfoil_atlas.png', dpi=300)
    plt.close()
    print("[+] Saved Figure 6: 'fig6_full_12_airfoil_atlas.png'")

def plot_figure7_contours(model, scaler):
    aoa_vals = np.linspace(-10, 14, 120)
    re_vals = np.linspace(50000, 1000000, 120)
    AA, RR = np.meshgrid(aoa_vals, re_vals)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    model.eval()

    for ax, (name, m, p, th) in zip(axes, [('NACA 0012 (Symmetric)', 0.0, 0.0, 12.0),
                                           ('NACA 4412 (Cambered)', 4.0, 4.0, 12.0)]):
        X_mesh = np.column_stack([
            np.full(AA.size, m), np.full(AA.size, p), np.full(AA.size, th),
            RR.ravel(), AA.ravel()
        ])
        with torch.no_grad():
            cd_mesh = model(torch.tensor(scaler.transform(X_mesh), dtype=torch.float32)).numpy().reshape(AA.shape)

        cf = ax.contourf(AA, RR / 1e5, cd_mesh, levels=22, cmap='viridis')
        cs = ax.contour(AA, RR / 1e5, cd_mesh, levels=10, colors='white', linewidths=0.6, alpha=0.6)
        ax.clabel(cs, inline=True, fontsize=7.5, fmt='%.3f')
        cbar = fig.colorbar(cf, ax=ax)
        cbar.set_label('Predicted Drag Coefficient ($C_d$)')
        ax.set_title(f'{name}: $C_d(\\alpha, Re)$ Surface')
        ax.set_xlabel('Angle of Attack $\\alpha$ (deg)')
        ax.set_ylabel('Reynolds Number ($Re \\times 10^5$)')

    plt.tight_layout()
    plt.savefig('fig7_drag_contours.png', dpi=300)
    plt.close()
    print("[+] Saved Figure 7: 'fig7_drag_contours.png'")

# =====================================================================
# 4. Run All Experiments, Print Tables 1-3, and Save Figures
# =====================================================================
def run_experiments():
    plot_figure1_geometries()

    df = pd.read_csv('airfoil_database.csv')
    features = ['max_camber', 'camber_pos', 'thickness', 'Reynolds', 'alpha']

    # --- TABLE 1: Dataset Summary Statistics ---
    print(f"\n================ TABLE 1: DATASET SUMMARY (N = {len(df)}) ================")
    for col in features + ['Cd']:
        print(f"{col:12s} | Min: {df[col].min():10.4f} | Max: {df[col].max():10.4f} | "
              f"Mean: {df[col].mean():10.4f} | Std: {df[col].std():10.4f}")

    X = df[features].values
    t = df[['Cd']].values

    X_train, X_temp, t_train, t_temp = train_test_split(X, t, test_size=0.30, random_state=42)
    X_val, X_test, t_val, t_test = train_test_split(X_temp, t_temp, test_size=0.50, random_state=42)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_va = scaler.transform(X_val)
    X_te = scaler.transform(X_test)

    # --- TABLE 2: Classical Baselines (Pseudoinverse Polynomial & KNN) ---
    print("\n================ TABLE 2: MODEL BENCHMARK ================")
    for deg in [2, 3]:
        poly = PolynomialFeatures(degree=deg)
        Phi_tr = poly.fit_transform(X_tr)
        Phi_te = poly.transform(X_te)
        w_star = np.linalg.pinv(Phi_tr) @ t_train
        preds = Phi_te @ w_star
        rmse = np.sqrt(np.mean((preds - t_test)**2))
        r2 = r2_score(t_test, preds)
        print(f"Polynomial Basis (M={deg}) | Params: {Phi_tr.shape[1]:6d} | Test RMSE: {rmse:.5f} | "
              f"Drag Counts: {rmse*1e4:6.1f} | R2: {r2:.4f}")

    knn = KNeighborsRegressor(n_neighbors=5, weights='distance')
    knn.fit(X_tr, t_train)
    knn_preds = knn.predict(X_te)
    knn_rmse = np.sqrt(np.mean((knn_preds - t_test)**2))
    print(f"K-Nearest Neighbors (K=5)| Params:    N/A | Test RMSE: {knn_rmse:.5f} | "
          f"Drag Counts: {knn_rmse*1e4:6.1f} | R2: {r2_score(t_test, knn_preds):.4f}")

    # PyTorch DataLoader with drop_last=True to prevent 1-sample BatchNorm crash
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(t_train, dtype=torch.float32)),
        batch_size=32, shuffle=True, drop_last=True
    )
    X_va_t = torch.tensor(X_va, dtype=torch.float32)
    t_va_t = torch.tensor(t_val, dtype=torch.float32)
    X_te_t = torch.tensor(X_te, dtype=torch.float32)

    def train_eval_model(model, opt_name='adamw', lr=1e-3, wd=1e-4, epochs=150):
        torch.manual_seed(42)
        criterion = nn.MSELoss()
        if opt_name == 'sgd':
            opt = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
        elif opt_name == 'rmsprop':
            opt = optim.RMSprop(model.parameters(), lr=lr, weight_decay=wd)
        else:
            opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

        val_curve = []
        best_loss = float('inf')
        best_w = None
        for _ in range(epochs):
            model.train()
            for bx, bt in train_loader:
                opt.zero_grad()
                loss = criterion(model(bx), bt)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                v_loss = criterion(model(X_va_t), t_va_t).item()
                val_curve.append(v_loss)
                if v_loss < best_loss:
                    best_loss = v_loss
                    best_w = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_w)
        model.eval()
        with torch.no_grad():
            te_preds = model(X_te_t).numpy()
        n_params = sum(p.numel() for p in model.parameters())
        return np.sqrt(best_loss), np.sqrt(np.mean((te_preds - t_test)**2)), r2_score(t_test, te_preds), n_params, val_curve, te_preds

    # Train Base FCNN & ResNet-FCNN
    base_model = FlexibleFCNN(hidden_dims=[64, 128, 64], act_name='relu', use_bn=True, dropout_p=0.0)
    _, test_rmse, r2_base, n_p, curve_adamw, base_preds = train_eval_model(base_model, 'adamw')
    print(f"Base FCNN [64,128,64]    | Params: {n_p:6d} | Test RMSE: {test_rmse:.5f} | "
          f"Drag Counts: {test_rmse*1e4:6.1f} | R2: {r2_base:.4f}")

    res_model = ResNetFCNN(width=128)
    _, res_rmse, r2_res, n_pres, _, _ = train_eval_model(res_model, 'adamw')
    print(f"ResNet-FCNN (2 Blocks)   | Params: {n_pres:6d} | Test RMSE: {res_rmse:.5f} | "
          f"Drag Counts: {res_rmse*1e4:6.1f} | R2: {r2_res:.4f}")

    # --- FIGURE 3: Optimizer Comparison Curves ---
    _, _, _, _, curve_sgd, _ = train_eval_model(FlexibleFCNN(), 'sgd', lr=1e-2)
    _, _, _, _, curve_rms, _ = train_eval_model(FlexibleFCNN(), 'rmsprop', lr=1e-3)

    plt.figure(figsize=(7, 4.5))
    plt.plot(curve_sgd, label='SGD + Momentum ($\\mu=0.9$)', lw=1.8, alpha=0.85)
    plt.plot(curve_rms, label='RMSprop ($\\beta=0.99$)', lw=1.8, alpha=0.85)
    plt.plot(curve_adamw, label='AdamW ($\\beta_1=0.9, \\beta_2=0.999, \\lambda=10^{-4}$)', lw=2.2)
    plt.yscale('log')
    plt.xlabel('Training Epoch')
    plt.ylabel('Validation MSE Loss (Log Scale)')
    plt.title('Validation Convergence Across Gradient Optimizers')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('fig3_optimizer_comparison.png', dpi=300)
    plt.close()
    print("[+] Saved Figure 3: 'fig3_optimizer_comparison.png'")

    # --- FIGURE 4: Parity Plot & Residual Error KDE ---
    residuals = (base_preds - t_test).flatten() * 1e4
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].scatter(t_test, base_preds, alpha=0.45, edgecolors='k', s=22, c='tab:blue')
    lims = [t_test.min(), t_test.max()]
    axes[0].plot(lims, lims, 'r--', lw=2, label='Ideal 1:1 Parity')
    axes[0].set_xlabel('Database Ground Truth $C_d$')
    axes[0].set_ylabel('Surrogate Predicted $C_d$')
    axes[0].set_title(f'(a) Test Set Parity ($R^2 = {r2_base:.4f}$, RMSE = {test_rmse:.5f})')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(residuals, bins=35, density=True, alpha=0.6, color='tab:orange', edgecolor='k', label='Error Histogram')
    mu_err, std_err = np.mean(residuals), np.std(residuals)
    x_grid = np.linspace(residuals.min(), residuals.max(), 200)
    pdf = (1.0 / (np.sqrt(2 * np.pi) * std_err)) * np.exp(-0.5 * ((x_grid - mu_err) / std_err)**2)
    axes[1].plot(x_grid, pdf, 'k-', lw=2, label=f'Gaussian Fit ($\\mu={mu_err:.1f}, \\sigma={std_err:.1f}$ cts)')
    axes[1].set_xlabel('Prediction Residual Error ($\\Delta C_d \\times 10^4$ Drag Counts)')
    axes[1].set_ylabel('Probability Density $p(e)$')
    axes[1].set_title('(b) Residual Error Density Distribution')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('fig4_parity_and_kde.png', dpi=300)
    plt.close()
    print("[+] Saved Figure 4: 'fig4_parity_and_kde.png'")

    # --- FIGURES 5, 6, 7: Polars, 12-Airfoil Atlas, and 2D Contours ---
    plot_figure5_0012_4412(base_model, scaler, df)
    plot_figure6_full_atlas(base_model, scaler, df)
    plot_figure7_contours(base_model, scaler)

    # --- TABLE 3: Architectural Variations (Ablation Study) ---
    print("\n================ TABLE 3: ABLATION VARIATIONS ================")
    variations = [
        ("Base [64, 128, 64], ReLU, BN=True, p=0.0", [64, 128, 64], 'relu', True, 0.0, 1e-4),
        ("(A) Shallow 1-Layer [64]", [64], 'relu', True, 0.0, 1e-4),
        ("(A) 2-Layer [64, 64]", [64, 64], 'relu', True, 0.0, 1e-4),
        ("(A) Deep 4-Layer [128, 256, 256, 128]", [128, 256, 256, 128], 'relu', True, 0.0, 1e-4),
        ("(B) Activation: Tanh", [64, 128, 64], 'tanh', True, 0.0, 1e-4),
        ("(B) Activation: Sigmoid", [64, 128, 64], 'sigmoid', True, 0.0, 1e-4),
        ("(C) No Batch Normalization (BN=False)", [64, 128, 64], 'relu', False, 0.0, 1e-4),
        ("(C) With Dropout (p_drop = 0.1)", [64, 128, 64], 'relu', True, 0.1, 1e-4),
        ("(C) High Dropout (p_drop = 0.3)", [64, 128, 64], 'relu', True, 0.3, 1e-4),
        ("(D) No L2 Weight Decay (lambda = 0)", [64, 128, 64], 'relu', True, 0.0, 0.0),
        ("(D) Heavy L2 Weight Decay (lambda = 1e-2)", [64, 128, 64], 'relu', True, 0.0, 1e-2),
    ]
    for label, dims, act, bn, drop, wd in variations:
        m_var = FlexibleFCNN(hidden_dims=dims, act_name=act, use_bn=bn, dropout_p=drop)
        v_rmse, t_rmse, r2_v, params_v, _, _ = train_eval_model(m_var, 'adamw', wd=wd, epochs=120)
        print(f"{label:42s} | Params: {params_v:6d} | Val RMSE: {v_rmse:.5f} | Test RMSE: {t_rmse:.5f} | R2: {r2_v:.4f}")

if __name__ == '__main__':
    run_experiments()