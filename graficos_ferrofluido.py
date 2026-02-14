#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
GERAÇÃO DE GRÁFICOS — MODELO DE FERROFLUIDO
Potencial Magnético com Estratificação Térmica e Gradiente de Campo

Autor: Luiz Tiago Wilcke
Data: 2026-02-14

Gera 15 gráficos com rótulos em português a partir dos resultados
do modelo numérico (resultados_ferrofluido.npz).
==============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
import os

# Diretório base
DIRETORIO_BASE = os.path.dirname(os.path.abspath(__file__))
DIRETORIO_GRAFICOS = os.path.join(DIRETORIO_BASE, 'graficos')

# Constantes para referência
MU0 = 1.2566370614359e-6
KB = 1.380649e-23
PI = np.pi
Md = 4.46e5
dp = 10.0e-9
phi_vol = 0.05
Ms = phi_vol * Md
m_part = (PI / 6.0) * dp**3 * Md


def funcao_langevin(xi):
    """L(ξ) = coth(ξ) - 1/ξ"""
    xi = np.asarray(xi, dtype=np.float64)
    resultado = np.zeros_like(xi)
    mascara = np.abs(xi) < 1e-4
    resultado[mascara] = xi[mascara] / 3.0 - xi[mascara]**3 / 45.0
    if np.any(~mascara):
        resultado[~mascara] = 1.0 / np.tanh(xi[~mascara]) - 1.0 / xi[~mascara]
    return resultado


def derivada_langevin(xi):
    """dL/dξ = 1/ξ² - 1/sinh²(ξ)"""
    xi = np.asarray(xi, dtype=np.float64)
    resultado = np.zeros_like(xi)
    mascara = np.abs(xi) < 1e-4
    resultado[mascara] = 1.0/3.0 - xi[mascara]**2 / 15.0
    if np.any(~mascara):
        resultado[~mascara] = 1.0 / xi[~mascara]**2 - 1.0 / np.sinh(xi[~mascara])**2
    return resultado


def configurar_estilo():
    """Configura estilo global dos gráficos."""
    plt.rcParams.update({
        'figure.figsize': (10, 8),
        'figure.dpi': 150,
        'font.size': 12,
        'font.family': 'serif',
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'legend.fontsize': 11,
        'figure.titlesize': 18,
        'axes.grid': True,
        'grid.alpha': 0.3,
    })


def grafico_01_potencial(dados):
    """
    Gráfico 1: Mapa de cor do potencial magnético φ(x,y)
    Equação: ∇²φ = -μ₀ ∇·M
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    X_mm = dados['X'] * 1e3
    Y_mm = dados['Y'] * 1e3
    im = ax.pcolormesh(X_mm, Y_mm, dados['potencial'],
                        cmap='RdBu_r', shading='auto')
    cb = fig.colorbar(im, ax=ax, label='Potencial Magnético φ [T·m]')
    cb.formatter.set_powerlimits((-2, 2))
    cb.update_ticks()
    ax.set_xlabel('Posição x [mm]')
    ax.set_ylabel('Posição y [mm]')
    ax.set_title('Potencial Magnético Escalar φ(x, y)\n'
                 r'Equação: $\nabla^2\phi = -\mu_0 \nabla \cdot \mathbf{M}$')
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig(os.path.join(DIRETORIO_GRAFICOS, 'potencial_magnetico.png'))
    plt.close()
    print('  [1/15] potencial_magnetico.png')


def grafico_02_campo_intensidade(dados):
    """
    Gráfico 2: Mapa de cor de |H|(x,y)
    Equação: H = H_ext - ∇φ
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    X_mm = dados['X'] * 1e3
    Y_mm = dados['Y'] * 1e3
    im = ax.pcolormesh(X_mm, Y_mm, dados['Hmag'] * 1e-3,
                        cmap='inferno', shading='auto')
    cb = fig.colorbar(im, ax=ax, label='Intensidade |H| [kA/m]')
    ax.set_xlabel('Posição x [mm]')
    ax.set_ylabel('Posição y [mm]')
    ax.set_title('Intensidade do Campo Magnético |H|(x, y)\n'
                 r'Equação: $\mathbf{H} = \mathbf{H}_{ext} - \nabla\phi$')
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig(os.path.join(DIRETORIO_GRAFICOS, 'campo_magnetico_intensidade.png'))
    plt.close()
    print('  [2/15] campo_magnetico_intensidade.png')


def grafico_03_campo_vetores(dados):
    """
    Gráfico 3: Campo vetorial de H(x,y)
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    X_mm = dados['X'] * 1e3
    Y_mm = dados['Y'] * 1e3
    passo = 10
    im = ax.pcolormesh(X_mm, Y_mm, dados['Hmag'] * 1e-3,
                        cmap='inferno', shading='auto', alpha=0.6)
    ax.quiver(X_mm[::passo, ::passo], Y_mm[::passo, ::passo],
              dados['Hx'][::passo, ::passo], dados['Hy'][::passo, ::passo],
              color='white', scale=None, alpha=0.9)
    fig.colorbar(im, ax=ax, label='|H| [kA/m]')
    ax.set_xlabel('Posição x [mm]')
    ax.set_ylabel('Posição y [mm]')
    ax.set_title('Vetores do Campo Magnético H(x, y)\n'
                 r'$\mathbf{H} = \mathbf{H}_{ext} - \nabla\phi$')
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig(os.path.join(DIRETORIO_GRAFICOS, 'campo_magnetico_vetores.png'))
    plt.close()
    print('  [3/15] campo_magnetico_vetores.png')


def grafico_04_magnetizacao(dados):
    """
    Gráfico 4: Mapa de cor da magnetização M(x,y)
    Equação: M = M_s · L(ξ), L(ξ) = coth(ξ) - 1/ξ
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    X_mm = dados['X'] * 1e3
    Y_mm = dados['Y'] * 1e3
    im = ax.pcolormesh(X_mm, Y_mm, dados['magnetizacao'],
                        cmap='plasma', shading='auto')
    cb = fig.colorbar(im, ax=ax, label='Magnetização M [A/m]')
    ax.set_xlabel('Posição x [mm]')
    ax.set_ylabel('Posição y [mm]')
    ax.set_title('Magnetização do Ferrofluido M(x, y)\n'
                 r'Equação: $M = M_s \cdot L(\xi)$, '
                 r'$L(\xi) = \coth(\xi) - 1/\xi$')
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig(os.path.join(DIRETORIO_GRAFICOS, 'magnetizacao.png'))
    plt.close()
    print('  [4/15] magnetizacao.png')


def grafico_05_temperatura(dados):
    """
    Gráfico 5: Perfil de temperatura T(x,y)
    Equação: T(x,y) = T_fria + (T_quente - T_fria)·y/L_y
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    X_mm = dados['X'] * 1e3
    Y_mm = dados['Y'] * 1e3
    im = ax.pcolormesh(X_mm, Y_mm, dados['temperatura'] - 273.15,
                        cmap='coolwarm', shading='auto')
    cb = fig.colorbar(im, ax=ax, label='Temperatura T [°C]')
    ax.set_xlabel('Posição x [mm]')
    ax.set_ylabel('Posição y [mm]')
    ax.set_title('Perfil de Temperatura Estratificado T(x, y)\n'
                 r'$T(y) = T_{fria} + (T_{quente} - T_{fria}) \cdot y / L_y$')
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig(os.path.join(DIRETORIO_GRAFICOS, 'temperatura.png'))
    plt.close()
    print('  [5/15] temperatura.png')


def grafico_06_forca_kelvin(dados):
    """
    Gráfico 6: Mapa de cor da força de Kelvin |f|(x,y)
    Equação: f = μ₀ · M · ∇|H|
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    X_mm = dados['X'] * 1e3
    Y_mm = dados['Y'] * 1e3
    im = ax.pcolormesh(X_mm, Y_mm, dados['forca_mag'],
                        cmap='hot', shading='auto')
    cb = fig.colorbar(im, ax=ax, label='Força de Kelvin |f| [N/m³]')
    cb.formatter.set_powerlimits((-2, 2))
    cb.update_ticks()
    ax.set_xlabel('Posição x [mm]')
    ax.set_ylabel('Posição y [mm]')
    ax.set_title('Intensidade da Força de Kelvin |f|(x, y)\n'
                 r'$\mathbf{f} = \mu_0 M \nabla |\mathbf{H}|$')
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig(os.path.join(DIRETORIO_GRAFICOS, 'forca_kelvin.png'))
    plt.close()
    print('  [6/15] forca_kelvin.png')


def grafico_07_forca_kelvin_vetores(dados):
    """
    Gráfico 7: Vetores da força de Kelvin
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    X_mm = dados['X'] * 1e3
    Y_mm = dados['Y'] * 1e3
    passo = 10
    im = ax.pcolormesh(X_mm, Y_mm, dados['forca_mag'],
                        cmap='hot', shading='auto', alpha=0.6)
    ax.quiver(X_mm[::passo, ::passo], Y_mm[::passo, ::passo],
              dados['forca_x'][::passo, ::passo],
              dados['forca_y'][::passo, ::passo],
              color='cyan', scale=None, alpha=0.9)
    fig.colorbar(im, ax=ax, label='|f| [N/m³]')
    ax.set_xlabel('Posição x [mm]')
    ax.set_ylabel('Posição y [mm]')
    ax.set_title('Vetores da Força de Kelvin f(x, y)\n'
                 r'$f_x = \mu_0 M \partial|H|/\partial x$, '
                 r'$f_y = \mu_0 M \partial|H|/\partial y$')
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig(os.path.join(DIRETORIO_GRAFICOS, 'forca_kelvin_vetores.png'))
    plt.close()
    print('  [7/15] forca_kelvin_vetores.png')


def grafico_08_perfil_potencial(dados):
    """
    Gráfico 8: Perfil do potencial na seção central vertical
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ic = dados['potencial'].shape[0] // 2
    y_mm = dados['y'] * 1e3
    ax.plot(y_mm, dados['potencial'][ic, :], 'b-', linewidth=2,
            label=r'$\phi(x=L_x/2, y)$')
    ax.set_xlabel('Posição y [mm]')
    ax.set_ylabel('Potencial Magnético φ [T·m]')
    ax.set_title('Perfil do Potencial Magnético na Seção Central\n'
                 r'$x = L_x/2$')
    ax.legend()
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(-2, 2))
    plt.tight_layout()
    plt.savefig(os.path.join(DIRETORIO_GRAFICOS, 'perfil_potencial_vertical.png'))
    plt.close()
    print('  [8/15] perfil_potencial_vertical.png')


def grafico_09_perfil_magnetizacao(dados):
    """
    Gráfico 9: Perfil da magnetização na seção central vertical
    Mostra efeito da estratificação T sobre M
    """
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ic = dados['magnetizacao'].shape[0] // 2
    y_mm = dados['y'] * 1e3

    cor1 = 'tab:red'
    ax1.set_xlabel('Posição y [mm]')
    ax1.set_ylabel('Magnetização M [A/m]', color=cor1)
    ax1.plot(y_mm, dados['magnetizacao'][ic, :], color=cor1, linewidth=2,
             label='Magnetização M')
    ax1.tick_params(axis='y', labelcolor=cor1)

    ax2 = ax1.twinx()
    cor2 = 'tab:blue'
    ax2.set_ylabel('Temperatura T [°C]', color=cor2)
    ax2.plot(y_mm, dados['temperatura'][ic, :] - 273.15, color=cor2,
             linewidth=2, linestyle='--', label='Temperatura T')
    ax2.tick_params(axis='y', labelcolor=cor2)

    ax1.set_title('Magnetização e Temperatura na Seção Central\n'
                  r'$M = M_s L(\xi)$, $\xi = \mu_0 m H/(k_B T)$')
    fig.legend(loc='upper right', bbox_to_anchor=(0.88, 0.88))
    plt.tight_layout()
    plt.savefig(os.path.join(DIRETORIO_GRAFICOS, 'perfil_magnetizacao_vertical.png'))
    plt.close()
    print('  [9/15] perfil_magnetizacao_vertical.png')


def grafico_10_convergencia():
    """
    Gráfico 10: Curva de convergência (resíduo vs iteração)
    """
    arquivo = os.path.join(DIRETORIO_BASE, 'convergencia_python.dat')
    if not os.path.exists(arquivo):
        print('  [10/15] AVISO: convergencia_python.dat não encontrado')
        return
    dados_conv = np.loadtxt(arquivo)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.semilogy(dados_conv[:, 0], dados_conv[:, 1], 'b-', linewidth=1, alpha=0.7)
    ax.set_xlabel('Número da Iteração')
    ax.set_ylabel('Resíduo Máximo')
    ax.set_title('Convergência do Método SOR\n'
                 r'$\phi_{novo} = (1-\omega)\phi_{ant} + \omega \phi_{GS}$, '
                 r'$\omega = 1.85$')
    ax.axhline(y=1e-10, color='r', linestyle='--', alpha=0.5, label='Tolerância')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(DIRETORIO_GRAFICOS, 'convergencia.png'))
    plt.close()
    print('  [10/15] convergencia.png')


def grafico_11_langevin():
    """
    Gráfico 11: Função de Langevin L(ξ)
    L(ξ) = coth(ξ) - 1/ξ
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    xi = np.linspace(0.001, 15, 1000)
    L = funcao_langevin(xi)
    dL = derivada_langevin(xi)

    ax.plot(xi, L, 'b-', linewidth=2.5, label=r'$L(\xi) = \coth(\xi) - 1/\xi$')
    ax.plot(xi, xi/3, 'r--', linewidth=1.5, alpha=0.7,
            label=r'Aproximação linear: $L \approx \xi/3$')
    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.5, label='Saturação (L=1)')
    ax.plot(xi, dL, 'g-', linewidth=1.5, alpha=0.8,
            label=r"$L'(\xi) = 1/\xi^2 - 1/\sinh^2(\xi)$")

    ax.set_xlabel('Parâmetro de Langevin ξ')
    ax.set_ylabel('L(ξ)')
    ax.set_title('Função de Langevin e sua Derivada\n'
                 r'$\xi = \mu_0 m H / (k_B T)$')
    ax.legend(fontsize=11)
    ax.set_xlim(0, 15)
    ax.set_ylim(-0.1, 1.1)
    plt.tight_layout()
    plt.savefig(os.path.join(DIRETORIO_GRAFICOS, 'funcao_langevin.png'))
    plt.close()
    print('  [11/15] funcao_langevin.png')


def grafico_12_piromagnetico(dados):
    """
    Gráfico 12: Coeficiente piromagnético ∂M/∂T
    Equação: ∂M/∂T = M_s · dL/dξ · dξ/dT
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    X_mm = dados['X'] * 1e3
    Y_mm = dados['Y'] * 1e3
    im = ax.pcolormesh(X_mm, Y_mm, dados['coef_piromagnetico'],
                        cmap='viridis', shading='auto')
    cb = fig.colorbar(im, ax=ax, label=r'$\partial M / \partial T$ [A/(m·K)]')
    ax.set_xlabel('Posição x [mm]')
    ax.set_ylabel('Posição y [mm]')
    ax.set_title('Coeficiente Piromagnético ∂M/∂T(x, y)\n'
                 r'$\frac{\partial M}{\partial T} = M_s \frac{dL}{d\xi}'
                 r'\frac{d\xi}{dT}$, '
                 r'$\frac{d\xi}{dT} = -\frac{\mu_0 m H}{k_B T^2}$')
    ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig(os.path.join(DIRETORIO_GRAFICOS, 'coeficiente_piromagnetico.png'))
    plt.close()
    print('  [12/15] coeficiente_piromagnetico.png')


def grafico_13_linhas_fluxo(dados):
    """
    Gráfico 13: Linhas de fluxo magnético
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    X_mm = dados['X'] * 1e3
    Y_mm = dados['Y'] * 1e3

    # Streamplot precisa dados em formato (y, x) para meshgrid 'xy'
    x_mm = dados['x'] * 1e3
    y_mm = dados['y'] * 1e3

    velocidade = np.sqrt(dados['Hx']**2 + dados['Hy']**2)
    lw = 2 * velocidade / velocidade.max()

    # pcolormesh de fundo
    ax.pcolormesh(X_mm, Y_mm, dados['Hmag'] * 1e-3,
                   cmap='inferno', shading='auto', alpha=0.4)

    # Streamplot (necessita transpor para formato correto)
    ax.streamplot(x_mm, y_mm,
                  dados['Hx'].T, dados['Hy'].T,
                  color='white', linewidth=1.5,
                  density=1.5, arrowsize=1.5)

    ax.set_xlabel('Posição x [mm]')
    ax.set_ylabel('Posição y [mm]')
    ax.set_title('Linhas de Fluxo do Campo Magnético\n'
                 r'$\mathbf{H} = \mathbf{H}_{ext} - \nabla\phi$')
    ax.set_aspect('equal')
    ax.set_xlim(x_mm[0], x_mm[-1])
    ax.set_ylim(y_mm[0], y_mm[-1])
    plt.tight_layout()
    plt.savefig(os.path.join(DIRETORIO_GRAFICOS, 'linhas_fluxo.png'))
    plt.close()
    print('  [13/15] linhas_fluxo.png')


def grafico_14_potencial_3d(dados):
    """
    Gráfico 14: Superfície 3D do potencial magnético
    """
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    X_mm = dados['X'] * 1e3
    Y_mm = dados['Y'] * 1e3
    passo = 4

    surf = ax.plot_surface(X_mm[::passo, ::passo], Y_mm[::passo, ::passo],
                            dados['potencial'][::passo, ::passo],
                            cmap='RdBu_r', alpha=0.85,
                            linewidth=0, antialiased=True)
    fig.colorbar(surf, ax=ax, label='φ [T·m]', shrink=0.6, pad=0.1)
    ax.set_xlabel('x [mm]')
    ax.set_ylabel('y [mm]')
    ax.set_zlabel('Potencial φ [T·m]')
    ax.set_title('Superfície 3D do Potencial Magnético\n'
                 r'$\nabla^2\phi = -\mu_0 \nabla \cdot \mathbf{M}$')
    ax.view_init(elev=30, azim=225)
    plt.tight_layout()
    plt.savefig(os.path.join(DIRETORIO_GRAFICOS, 'potencial_3d.png'))
    plt.close()
    print('  [14/15] potencial_3d.png')


def grafico_15_comparacao_fortran_python():
    """
    Gráfico 15: Comparação entre resultados Fortran e Python
    Perfil central (x = Lx/2)
    """
    arq_fortran = os.path.join(DIRETORIO_BASE, 'perfil_central_fortran.dat')
    arq_python = os.path.join(DIRETORIO_BASE, 'perfil_central_python.dat')

    if not os.path.exists(arq_fortran):
        print('  [15/15] AVISO: perfil_central_fortran.dat não encontrado — pulando')
        return
    if not os.path.exists(arq_python):
        print('  [15/15] AVISO: perfil_central_python.dat não encontrado — pulando')
        return

    dados_f = np.loadtxt(arq_fortran)
    dados_p = np.loadtxt(arq_python)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # y em mm
    y_f = dados_f[:, 0] * 1e3
    y_p = dados_p[:, 0] * 1e3

    # (a) Potencial
    ax = axes[0, 0]
    ax.plot(y_f, dados_f[:, 2], 'b-', linewidth=2, label='Fortran')
    ax.plot(y_p, dados_p[:, 2], 'r--', linewidth=2, label='Python')
    ax.set_xlabel('y [mm]')
    ax.set_ylabel('φ [T·m]')
    ax.set_title('Potencial Magnético φ')
    ax.legend()
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(-2, 2))

    # (b) Campo magnético
    ax = axes[0, 1]
    ax.plot(y_f, dados_f[:, 3] * 1e-3, 'b-', linewidth=2, label='Fortran')
    ax.plot(y_p, dados_p[:, 3] * 1e-3, 'r--', linewidth=2, label='Python')
    ax.set_xlabel('y [mm]')
    ax.set_ylabel('|H| [kA/m]')
    ax.set_title('Campo Magnético |H|')
    ax.legend()

    # (c) Magnetização
    ax = axes[1, 0]
    ax.plot(y_f, dados_f[:, 4], 'b-', linewidth=2, label='Fortran')
    ax.plot(y_p, dados_p[:, 4], 'r--', linewidth=2, label='Python')
    ax.set_xlabel('y [mm]')
    ax.set_ylabel('M [A/m]')
    ax.set_title('Magnetização M')
    ax.legend()

    # (d) Força de Kelvin
    ax = axes[1, 1]
    ax.plot(y_f, dados_f[:, 5], 'b-', linewidth=2, label='Fortran')
    ax.plot(y_p, dados_p[:, 5], 'r--', linewidth=2, label='Python')
    ax.set_xlabel('y [mm]')
    ax.set_ylabel('|f| [N/m³]')
    ax.set_title('Força de Kelvin |f|')
    ax.legend()
    ax.ticklabel_format(style='scientific', axis='y', scilimits=(-2, 2))

    fig.suptitle('Comparação Fortran vs Python — Perfil Central (x = Lx/2)',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(DIRETORIO_GRAFICOS, 'comparacao_fortran_python.png'))
    plt.close()
    print('  [15/15] comparacao_fortran_python.png')


def main():
    """Programa principal de geração de gráficos."""
    print('=' * 60)
    print(' GERAÇÃO DE GRÁFICOS — MODELO DE FERROFLUIDO')
    print(' Autor: Luiz Tiago Wilcke')
    print('=' * 60)
    print()

    configurar_estilo()

    # Criar diretório de gráficos
    os.makedirs(DIRETORIO_GRAFICOS, exist_ok=True)

    # Carregar dados
    arquivo_npz = os.path.join(DIRETORIO_BASE, 'resultados_ferrofluido.npz')
    if not os.path.exists(arquivo_npz):
        print(f'ERRO: Arquivo {arquivo_npz} não encontrado!')
        print('Execute primeiro: python3 modelo_ferrofluido.py')
        return

    dados = np.load(arquivo_npz)
    print(f'Dados carregados de {arquivo_npz}')
    print(f'Grade: {dados["x"].shape[0]} x {dados["y"].shape[0]}')
    print()
    print('Gerando gráficos...')

    # Gerar todos os 15 gráficos
    grafico_01_potencial(dados)
    grafico_02_campo_intensidade(dados)
    grafico_03_campo_vetores(dados)
    grafico_04_magnetizacao(dados)
    grafico_05_temperatura(dados)
    grafico_06_forca_kelvin(dados)
    grafico_07_forca_kelvin_vetores(dados)
    grafico_08_perfil_potencial(dados)
    grafico_09_perfil_magnetizacao(dados)
    grafico_10_convergencia()
    grafico_11_langevin()
    grafico_12_piromagnetico(dados)
    grafico_13_linhas_fluxo(dados)
    grafico_14_potencial_3d(dados)
    grafico_15_comparacao_fortran_python()

    print()
    print(f'Todos os gráficos salvos em: {DIRETORIO_GRAFICOS}/')
    print('Geração concluída com sucesso!')
    print('=' * 60)


if __name__ == '__main__':
    main()
