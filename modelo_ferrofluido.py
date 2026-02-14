#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
MODELO MATEMÁTICO: POTENCIAL MAGNÉTICO DE FERROFLUIDO
COM ESTRATIFICAÇÃO TÉRMICA E GRADIENTE DE CAMPO

Autor: Luiz Tiago Wilcke
Data: 2026-02-14

DESCRIÇÃO:
  Resolve numericamente o potencial magnético escalar de um ferrofluido
  (nanopartículas de Fe3O4 em óleo carreador) confinado em domínio 2D,
  sujeito a estratificação térmica vertical e campo magnético externo
  não-uniforme.

EQUAÇÕES GOVERNANTES:

  1) Equação de Poisson para o potencial magnético escalar φ:
     ∇²φ = -μ₀ ∇·M
     onde M é a magnetização do ferrofluido.

  2) Campo magnético total:
     H = H_ext - ∇φ
     H_ext é o campo externo aplicado (não-uniforme).

  3) Magnetização via função de Langevin:
     M(H,T) = M_s · L(ξ)
     L(ξ) = coth(ξ) - 1/ξ   (função de Langevin)
     ξ = μ₀·m·H / (k_B·T)   (parâmetro de Langevin)
     M_s = φ_vol · M_d       (magnetização de saturação do ferrofluido)
     M_d = magnetização de domínio do material magnético (Fe3O4)
     φ_vol = fração volumétrica de partículas magnéticas
     m = (π/6)·d³·M_d        (momento magnético de uma partícula)
     d = diâmetro da nanopartícula

  4) Perfil de temperatura estratificado (linear):
     T(x,y) = T_fria + (T_quente - T_fria) · y / L_y
     T_fria = temperatura na base (y=0)
     T_quente = temperatura no topo (y=L_y)

  5) Campo externo com gradiente:
     H_ext_x(x,y) = 0
     H_ext_y(x,y) = H_0 · (1 + α·y/L_y)
     H_0 = intensidade de referência do campo
     α = parâmetro de gradiente do campo

  6) Força volumétrica de Kelvin:
     f = μ₀ · (M · ∇)H
     f_x = μ₀ · M · ∂|H|/∂x
     f_y = μ₀ · M · ∂|H|/∂y

  7) Coeficiente piromagnético:
     ∂M/∂T = M_s · dL/dξ · dξ/dT
     dL/dξ = 1/ξ² - 1/sinh²(ξ)  (derivada da função de Langevin)
     dξ/dT = -μ₀·m·H / (k_B·T²)

MÉTODO NUMÉRICO:
  - Discretização por diferenças finitas centradas em grade 2D
  - Solução iterativa SOR (Successive Over-Relaxation)
  - Iteração auto-consistente: φ → H → M(H,T) → fonte → φ
  - Condições de contorno: φ = 0 nas fronteiras (Dirichlet)

SAÍDAS (13 dígitos de precisão):
  potencial_python.dat       - campo φ(x,y)
  campo_magnetico_python.dat - |H|(x,y), Hx(x,y), Hy(x,y)
  magnetizacao_python.dat    - M(x,y)
  temperatura_python.dat     - T(x,y)
  forca_kelvin_python.dat    - |f|(x,y), fx(x,y), fy(x,y)
  convergencia_python.dat    - resíduo vs iteração
  perfil_central_python.dat  - perfis na seção central x = L_x/2
==============================================================================
"""

import numpy as np
import os
import sys
import time

# ==============================================================================
# CONSTANTES FÍSICAS
# ==============================================================================
# μ₀ = permeabilidade magnética do vácuo [T·m/A]
MU0 = 1.2566370614359e-6
# k_B = constante de Boltzmann [J/K]
KB = 1.380649e-23
# π
PI = np.pi

# ==============================================================================
# PARÂMETROS DO FERROFLUIDO (Fe3O4 em óleo carreador)
# ==============================================================================
# M_d = magnetização de domínio do Fe3O4 [A/m]
Md = 4.46e5
# d_p = diâmetro da nanopartícula [m] (10 nm)
dp = 10.0e-9
# φ_vol = fração volumétrica de partículas magnéticas
phi_vol = 0.05
# M_s = magnetização de saturação do ferrofluido [A/m]
# Equação: M_s = φ_vol · M_d
Ms = phi_vol * Md
# m_part = momento magnético de uma partícula [A·m²]
# Equação: m = (π/6)·d³·M_d
m_part = (PI / 6.0) * dp**3 * Md

# ==============================================================================
# PARÂMETROS DO DOMÍNIO
# ==============================================================================
# L_x, L_y = dimensões do domínio [m]
Lx = 0.01  # 1 cm
Ly = 0.01  # 1 cm
# Nx, Ny = número de pontos na grade
Nx = 201
Ny = 201

# ==============================================================================
# PARÂMETROS TÉRMICOS (Estratificação)
# ==============================================================================
# T_fria = temperatura na base y=0 [K]
T_fria = 293.15  # 20°C
# T_quente = temperatura no topo y=Ly [K]
T_quente = 353.15  # 80°C

# ==============================================================================
# PARÂMETROS DO CAMPO MAGNÉTICO EXTERNO
# ==============================================================================
# H_0 = intensidade de referência do campo [A/m]
H0 = 1.0e4  # 10 kA/m
# alpha_grad = parâmetro de gradiente do campo (adimensional)
alpha_grad = 0.5

# ==============================================================================
# PARÂMETROS NUMÉRICOS
# ==============================================================================
# omega_sor = fator de relaxação SOR (1 < ω < 2 para sobre-relaxação)
omega_sor = 1.85
# tol = tolerância de convergência do SOR
tol = 1.0e-10
# max_iter_poisson = iterações máximas do SOR por ciclo
max_iter_poisson = 5000
# max_iter_acoplamento = iterações de acoplamento auto-consistente
max_iter_acoplamento = 50
# tol_acoplamento = tolerância para convergência do acoplamento
tol_acoplamento = 1.0e-8


def funcao_langevin(xi):
    """
    Função de Langevin: L(ξ) = coth(ξ) - 1/ξ

    Para ξ pequeno (ξ < 1e-4): L(ξ) ≈ ξ/3 - ξ³/45
    (expansão de Taylor para evitar divisão por zero e instabilidade numérica)

    Parâmetros:
        xi : array ou escalar — parâmetro de Langevin ξ = μ₀·m·H/(k_B·T)

    Retorna:
        L : array ou escalar — valor da função de Langevin
    """
    xi = np.asarray(xi, dtype=np.float64)
    resultado = np.zeros_like(xi)
    # Para valores pequenos → expansão de Taylor
    mascara_pequeno = np.abs(xi) < 1.0e-4
    # Para valores grandes → fórmula completa
    mascara_grande = ~mascara_pequeno

    # L(ξ) ≈ ξ/3 - ξ³/45  (Taylor para ξ → 0)
    resultado[mascara_pequeno] = (xi[mascara_pequeno] / 3.0
                                   - xi[mascara_pequeno]**3 / 45.0)
    # L(ξ) = coth(ξ) - 1/ξ = 1/tanh(ξ) - 1/ξ
    if np.any(mascara_grande):
        resultado[mascara_grande] = (1.0 / np.tanh(xi[mascara_grande])
                                      - 1.0 / xi[mascara_grande])
    return resultado


def derivada_langevin(xi):
    """
    Derivada da função de Langevin: dL/dξ = 1/ξ² - 1/sinh²(ξ)

    Para ξ pequeno (ξ < 1e-4): dL/dξ ≈ 1/3 - ξ²/15
    (expansão de Taylor)

    Parâmetros:
        xi : array — parâmetro de Langevin

    Retorna:
        dL : array — derivada dL/dξ
    """
    xi = np.asarray(xi, dtype=np.float64)
    resultado = np.zeros_like(xi)
    mascara_pequeno = np.abs(xi) < 1.0e-4
    mascara_grande = ~mascara_pequeno

    # dL/dξ ≈ 1/3 - ξ²/15  (Taylor para ξ → 0)
    resultado[mascara_pequeno] = (1.0/3.0 - xi[mascara_pequeno]**2 / 15.0)
    # dL/dξ = 1/ξ² - 1/sinh²(ξ)
    if np.any(mascara_grande):
        resultado[mascara_grande] = (1.0 / xi[mascara_grande]**2
                                      - 1.0 / np.sinh(xi[mascara_grande])**2)
    return resultado


def main():
    """Programa principal do modelo de ferrofluido."""
    print('=' * 60)
    print(' MODELO DE POTENCIAL MAGNÉTICO DE FERROFLUIDO')
    print(' COM ESTRATIFICAÇÃO TÉRMICA E GRADIENTE DE CAMPO')
    print(' Autor: Luiz Tiago Wilcke')
    print('=' * 60)
    print()

    tempo_inicio = time.time()

    # ------------------------------------------------------------------
    # INICIALIZAÇÃO DA GRADE
    # ------------------------------------------------------------------
    # Espaçamento: dx = L_x/(N_x-1), dy = L_y/(N_y-1)
    dx = Lx / (Nx - 1)
    dy = Ly / (Ny - 1)
    x = np.linspace(0, Lx, Nx)
    y = np.linspace(0, Ly, Ny)
    # Grades 2D (X[i,j], Y[i,j]) para indexação [x_index, y_index]
    X, Y = np.meshgrid(x, y, indexing='ij')

    print(f' Grade: {Nx} x {Ny}')
    print(f' Domínio: {Lx*1e3:.4f} mm x {Ly*1e3:.4f} mm')
    print(f' dx = dy = {dx*1e6:.4f} μm')
    print(f' Ms = {Ms:.6e} A/m')
    print(f' m_part = {m_part:.6e} A·m²')
    print(f' T_fria = {T_fria:.2f} K, T_quente = {T_quente:.2f} K')
    print(f' H0 = {H0:.6e} A/m')
    print(f' alpha_grad = {alpha_grad:.3f}')
    print(f' omega_SOR = {omega_sor:.3f}')
    print()

    # ------------------------------------------------------------------
    # CAMPO DE TEMPERATURA ESTRATIFICADO (Eq. 4)
    # T(x,y) = T_fria + (T_quente - T_fria) · y / L_y
    # ------------------------------------------------------------------
    temperatura = T_fria + (T_quente - T_fria) * Y / Ly

    # ------------------------------------------------------------------
    # CONDIÇÃO INICIAL: φ = 0
    # ------------------------------------------------------------------
    potencial = np.zeros((Nx, Ny), dtype=np.float64)
    fonte = np.zeros((Nx, Ny), dtype=np.float64)

    # Vetores para armazenar convergência
    lista_convergencia = []

    # ==================================================================
    # LAÇO DE ACOPLAMENTO AUTO-CONSISTENTE
    # Iteração: φ → H → M(H,T) → fonte → φ
    # ==================================================================
    print('Iniciando iteração auto-consistente...')
    print()

    for iter_acopl in range(1, max_iter_acoplamento + 1):

        # --- Passo 1: Calcular H = H_ext - ∇φ (Eq. 2 e 5) ---
        # Campo externo com gradiente (Eq. 5):
        # H_ext_x = 0
        # H_ext_y = H_0 · (1 + α · y/L_y)
        campo_ext_x = np.zeros((Nx, Ny))
        campo_ext_y = H0 * (1.0 + alpha_grad * Y / Ly)

        # Gradiente de φ por diferenças finitas centradas:
        # ∂φ/∂x ≈ (φ(i+1,j) - φ(i-1,j)) / (2·dx)
        # ∂φ/∂y ≈ (φ(i,j+1) - φ(i,j-1)) / (2·dy)
        grad_phi_x = np.zeros((Nx, Ny))
        grad_phi_y = np.zeros((Nx, Ny))
        grad_phi_x[1:-1, :] = (potencial[2:, :] - potencial[:-2, :]) / (2.0 * dx)
        grad_phi_x[0, :] = (potencial[1, :] - potencial[0, :]) / dx
        grad_phi_x[-1, :] = (potencial[-1, :] - potencial[-2, :]) / dx
        grad_phi_y[:, 1:-1] = (potencial[:, 2:] - potencial[:, :-2]) / (2.0 * dy)
        grad_phi_y[:, 0] = (potencial[:, 1] - potencial[:, 0]) / dy
        grad_phi_y[:, -1] = (potencial[:, -1] - potencial[:, -2]) / dy

        # H = H_ext - ∇φ  (Eq. 2)
        Hx = campo_ext_x - grad_phi_x
        Hy = campo_ext_y - grad_phi_y
        # |H| = sqrt(Hx² + Hy²)
        Hmag = np.sqrt(Hx**2 + Hy**2)

        # --- Passo 2: Calcular M(H,T) via Langevin (Eq. 3) ---
        # Parâmetro de Langevin: ξ = μ₀·m·H / (k_B·T)
        xi_langevin = MU0 * m_part * Hmag / (KB * temperatura)
        # Função de Langevin: L(ξ) = coth(ξ) - 1/ξ
        L_val = funcao_langevin(xi_langevin)
        # M = M_s · L(ξ)
        magnetizacao = Ms * L_val

        # Componentes da magnetização (M paralelo a H):
        # M_x = M · H_x/|H|, M_y = M · H_y/|H|
        with np.errstate(divide='ignore', invalid='ignore'):
            Mx = np.where(Hmag > 1e-10, magnetizacao * Hx / Hmag, 0.0)
            My = np.where(Hmag > 1e-10, magnetizacao * Hy / Hmag, 0.0)

        # --- Passo 3: Calcular termo fonte: -μ₀ ∇·M ---
        # fonte(i,j) = -μ₀ · (∂Mx/∂x + ∂My/∂y)
        # Diferenças finitas centradas:
        # ∂Mx/∂x ≈ (Mx(i+1,j) - Mx(i-1,j)) / (2·dx)
        # ∂My/∂y ≈ (My(i,j+1) - My(i,j-1)) / (2·dy)
        fonte[:, :] = 0.0
        dMx_dx = np.zeros((Nx, Ny))
        dMy_dy = np.zeros((Nx, Ny))
        dMx_dx[1:-1, :] = (Mx[2:, :] - Mx[:-2, :]) / (2.0 * dx)
        dMy_dy[:, 1:-1] = (My[:, 2:] - My[:, :-2]) / (2.0 * dy)
        fonte[1:-1, 1:-1] = -MU0 * (dMx_dx[1:-1, 1:-1] + dMy_dy[1:-1, 1:-1])

        # --- Passo 4: Resolver ∇²φ = fonte por SOR ---
        # Discretização do Laplaciano por diferenças finitas centradas:
        # ∇²φ ≈ (φ(i+1,j) + φ(i-1,j) - 2φ(i,j))/dx²
        #      + (φ(i,j+1) + φ(i,j-1) - 2φ(i,j))/dy²
        #
        # Rearranjando para iteração de Gauss-Seidel:
        # φ_new(i,j) = [φ(i+1,j)/dx² + φ(i-1,j)/dx²
        #             + φ(i,j+1)/dy² + φ(i,j-1)/dy²
        #             - fonte(i,j)] / [2/dx² + 2/dy²]
        #
        # SOR: φ(i,j) = (1-ω)·φ_old(i,j) + ω·φ_new(i,j)

        potencial_anterior = potencial.copy()
        coef_diag = 2.0 / dx**2 + 2.0 / dy**2

        for iteracao in range(1, max_iter_poisson + 1):
            residuo_max = 0.0
            for j in range(1, Ny - 1):
                for i in range(1, Nx - 1):
                    phi_novo = (
                        (potencial[i+1, j] + potencial[i-1, j]) / dx**2
                        + (potencial[i, j+1] + potencial[i, j-1]) / dy**2
                        - fonte[i, j]
                    ) / coef_diag

                    phi_novo = (1.0 - omega_sor) * potencial[i, j] + omega_sor * phi_novo
                    residuo = abs(phi_novo - potencial[i, j])
                    if residuo > residuo_max:
                        residuo_max = residuo
                    potencial[i, j] = phi_novo

            lista_convergencia.append((len(lista_convergencia) + 1, residuo_max))

            if residuo_max < tol:
                break

        # Verificar convergência do acoplamento
        diff_max = np.max(np.abs(potencial - potencial_anterior))

        print(f' Acoplamento iter {iter_acopl:3d}: diff_phi = {diff_max:.5e}, '
              f'Poisson iters = {min(iteracao, max_iter_poisson):5d}, '
              f'residuo = {residuo_max:.5e}')

        if diff_max < tol_acoplamento and iter_acopl > 1:
            print()
            print(f' Convergência atingida em {iter_acopl} iterações de acoplamento.')
            break

    # ==================================================================
    # CALCULAR CAMPOS FINAIS
    # ==================================================================
    print()
    print('Calculando campos finais...')

    # Recalcular H e M com φ final
    grad_phi_x[1:-1, :] = (potencial[2:, :] - potencial[:-2, :]) / (2.0 * dx)
    grad_phi_x[0, :] = (potencial[1, :] - potencial[0, :]) / dx
    grad_phi_x[-1, :] = (potencial[-1, :] - potencial[-2, :]) / dx
    grad_phi_y[:, 1:-1] = (potencial[:, 2:] - potencial[:, :-2]) / (2.0 * dy)
    grad_phi_y[:, 0] = (potencial[:, 1] - potencial[:, 0]) / dy
    grad_phi_y[:, -1] = (potencial[:, -1] - potencial[:, -2]) / dy

    Hx = campo_ext_x - grad_phi_x
    Hy = campo_ext_y - grad_phi_y
    Hmag = np.sqrt(Hx**2 + Hy**2)

    xi_langevin = MU0 * m_part * Hmag / (KB * temperatura)
    L_val = funcao_langevin(xi_langevin)
    magnetizacao = Ms * L_val

    with np.errstate(divide='ignore', invalid='ignore'):
        Mx = np.where(Hmag > 1e-10, magnetizacao * Hx / Hmag, 0.0)
        My = np.where(Hmag > 1e-10, magnetizacao * Hy / Hmag, 0.0)

    # Força de Kelvin (Eq. 6):
    # f_x = μ₀ · M · ∂|H|/∂x
    # f_y = μ₀ · M · ∂|H|/∂y
    dHmag_dx = np.zeros((Nx, Ny))
    dHmag_dy = np.zeros((Nx, Ny))
    dHmag_dx[1:-1, :] = (Hmag[2:, :] - Hmag[:-2, :]) / (2.0 * dx)
    dHmag_dy[:, 1:-1] = (Hmag[:, 2:] - Hmag[:, :-2]) / (2.0 * dy)

    forca_x = MU0 * magnetizacao * dHmag_dx
    forca_y = MU0 * magnetizacao * dHmag_dy
    forca_mag = np.sqrt(forca_x**2 + forca_y**2)

    # Coeficiente piromagnético (Eq. 7):
    # ∂M/∂T = M_s · dL/dξ · dξ/dT
    # dξ/dT = -μ₀·m·H / (k_B·T²)
    dL_dxi = derivada_langevin(xi_langevin)
    dxi_dT = -MU0 * m_part * Hmag / (KB * temperatura**2)
    coef_piromagnetico = Ms * dL_dxi * dxi_dT

    # ==================================================================
    # EXPORTAR RESULTADOS COM 13 DÍGITOS DE PRECISÃO
    # ==================================================================
    print('Exportando resultados...')
    diretorio = os.path.dirname(os.path.abspath(__file__))

    # --- Potencial magnético ---
    with open(os.path.join(diretorio, 'potencial_python.dat'), 'w') as f:
        f.write('# x [m]                      y [m]                      phi [T.m]\n')
        for j in range(Ny):
            for i in range(Nx):
                f.write(f'{x[i]:.13e} {y[j]:.13e} {potencial[i,j]:.13e}\n')
            f.write('\n')

    # --- Campo magnético ---
    with open(os.path.join(diretorio, 'campo_magnetico_python.dat'), 'w') as f:
        f.write('# x [m]  y [m]  |H| [A/m]  Hx [A/m]  Hy [A/m]\n')
        for j in range(Ny):
            for i in range(Nx):
                f.write(f'{x[i]:.13e} {y[j]:.13e} {Hmag[i,j]:.13e} '
                        f'{Hx[i,j]:.13e} {Hy[i,j]:.13e}\n')
            f.write('\n')

    # --- Magnetização ---
    with open(os.path.join(diretorio, 'magnetizacao_python.dat'), 'w') as f:
        f.write('# x [m]  y [m]  M [A/m]  Mx [A/m]  My [A/m]\n')
        for j in range(Ny):
            for i in range(Nx):
                f.write(f'{x[i]:.13e} {y[j]:.13e} {magnetizacao[i,j]:.13e} '
                        f'{Mx[i,j]:.13e} {My[i,j]:.13e}\n')
            f.write('\n')

    # --- Temperatura ---
    with open(os.path.join(diretorio, 'temperatura_python.dat'), 'w') as f:
        f.write('# x [m]  y [m]  T [K]\n')
        for j in range(Ny):
            for i in range(Nx):
                f.write(f'{x[i]:.13e} {y[j]:.13e} {temperatura[i,j]:.13e}\n')
            f.write('\n')

    # --- Força de Kelvin ---
    with open(os.path.join(diretorio, 'forca_kelvin_python.dat'), 'w') as f:
        f.write('# x [m]  y [m]  |f| [N/m3]  fx [N/m3]  fy [N/m3]\n')
        for j in range(Ny):
            for i in range(Nx):
                f.write(f'{x[i]:.13e} {y[j]:.13e} {forca_mag[i,j]:.13e} '
                        f'{forca_x[i,j]:.13e} {forca_y[i,j]:.13e}\n')
            f.write('\n')

    # --- Coeficiente piromagnético ---
    with open(os.path.join(diretorio, 'piromagnetico_python.dat'), 'w') as f:
        f.write('# x [m]  y [m]  dM/dT [A/(m·K)]\n')
        for j in range(Ny):
            for i in range(Nx):
                f.write(f'{x[i]:.13e} {y[j]:.13e} {coef_piromagnetico[i,j]:.13e}\n')
            f.write('\n')

    # --- Convergência ---
    with open(os.path.join(diretorio, 'convergencia_python.dat'), 'w') as f:
        f.write('# iteracao  residuo\n')
        for it, res in lista_convergencia:
            f.write(f'{it:10d} {res:.13e}\n')

    # --- Perfil central (x = Lx/2) ---
    ic = Nx // 2  # índice central
    with open(os.path.join(diretorio, 'perfil_central_python.dat'), 'w') as f:
        f.write('# y [m]  T [K]  phi [T.m]  |H| [A/m]  M [A/m]  |f| [N/m3]  dM/dT [A/(m.K)]\n')
        for j in range(Ny):
            f.write(f'{y[j]:.13e} {temperatura[ic,j]:.13e} {potencial[ic,j]:.13e} '
                    f'{Hmag[ic,j]:.13e} {magnetizacao[ic,j]:.13e} '
                    f'{forca_mag[ic,j]:.13e} {coef_piromagnetico[ic,j]:.13e}\n')

    # ==================================================================
    # SALVAR DADOS COMO NPZ PARA GERAÇÃO DE GRÁFICOS
    # ==================================================================
    np.savez(os.path.join(diretorio, 'resultados_ferrofluido.npz'),
             x=x, y=y, X=X, Y=Y,
             potencial=potencial,
             temperatura=temperatura,
             Hx=Hx, Hy=Hy, Hmag=Hmag,
             magnetizacao=magnetizacao, Mx=Mx, My=My,
             forca_x=forca_x, forca_y=forca_y, forca_mag=forca_mag,
             coef_piromagnetico=coef_piromagnetico,
             xi_langevin=xi_langevin)

    tempo_total = time.time() - tempo_inicio

    # ==================================================================
    # RESUMO DOS RESULTADOS
    # ==================================================================
    print()
    print('=' * 60)
    print(' RESUMO DOS RESULTADOS')
    print('=' * 60)
    print(f' phi_max   = {np.max(potencial):.13e}')
    print(f' phi_min   = {np.min(potencial):.13e}')
    print(f' |H|_max   = {np.max(Hmag):.13e}')
    print(f' |H|_min   = {np.min(Hmag):.13e}')
    print(f' M_max     = {np.max(magnetizacao):.13e}')
    print(f' M_min     = {np.min(magnetizacao):.13e}')
    print(f' |f|_max   = {np.max(forca_mag):.13e}')
    print(f' T_min     = {np.min(temperatura):.13e}')
    print(f' T_max     = {np.max(temperatura):.13e}')
    print(f' dM/dT_min = {np.min(coef_piromagnetico):.13e}')
    print(f' dM/dT_max = {np.max(coef_piromagnetico):.13e}')
    print()
    print(f' Tempo de execução: {tempo_total:.2f} s')
    print()
    print(' Arquivos gerados:')
    print('   potencial_python.dat')
    print('   campo_magnetico_python.dat')
    print('   magnetizacao_python.dat')
    print('   temperatura_python.dat')
    print('   forca_kelvin_python.dat')
    print('   piromagnetico_python.dat')
    print('   convergencia_python.dat')
    print('   perfil_central_python.dat')
    print('   resultados_ferrofluido.npz')
    print()
    print(' Simulação concluída com sucesso!')
    print('=' * 60)


if __name__ == '__main__':
    main()
