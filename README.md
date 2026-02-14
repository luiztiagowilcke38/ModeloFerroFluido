# Modelo Matemático: Potencial Magnético de Ferrofluido com Estratificação Térmica e Gradiente de Campo

**Autor:** Luiz Tiago Wilcke  
**Data:** 2026-02-14  
**Linguagens:** Fortran 90 / Python 3

---

## Descrição

Implementação numérica da solução do **potencial magnético escalar** de um **ferrofluido** (nanopartículas de Fe₃O₄ suspensas em óleo carreador) confinado em domínio bidimensional, sujeito a:

- **Estratificação térmica vertical** (gradiente linear de temperatura)
- **Campo magnético externo não-uniforme** (gradiente vertical de campo)

O acoplamento entre o campo magnético e a temperatura cria uma distribuição **não-linear** de magnetização, resolvida iterativamente via **função de Langevin**.

---

## Equações Governantes

### 1. Equação de Poisson para o Potencial Magnético Escalar

$$\nabla^2 \phi = -\mu_0 \, \nabla \cdot \mathbf{M}$$

onde $\phi$ é o potencial magnético escalar e $\mathbf{M}$ é a magnetização do ferrofluido.

### 2. Campo Magnético Total

$$\mathbf{H} = \mathbf{H}_{\text{ext}} - \nabla\phi$$

### 3. Campo Externo com Gradiente

$$H_{\text{ext},x}(x,y) = 0$$

$$H_{\text{ext},y}(x,y) = H_0 \left(1 + \alpha \, \frac{y}{L_y}\right)$$

onde $H_0 = 10 \text{ kA/m}$ é a intensidade de referência e $\alpha = 0.5$ é o parâmetro de gradiente.

### 4. Magnetização via Função de Langevin

$$M(H, T) = M_s \cdot L(\xi)$$

$$L(\xi) = \coth(\xi) - \frac{1}{\xi}$$

$$\xi = \frac{\mu_0 \, m \, H}{k_B \, T}$$

onde:
- $M_s = \varphi_{\text{vol}} \cdot M_d$ é a magnetização de saturação do ferrofluido
- $m = \frac{\pi}{6} d^3 M_d$ é o momento magnético de uma partícula
- $\varphi_{\text{vol}}$ é a fração volumétrica de partículas magnéticas
- $M_d$ é a magnetização de domínio do Fe₃O₄
- $d$ é o diâmetro da nanopartícula

### 5. Perfil de Temperatura Estratificado

$$T(x,y) = T_{\text{fria}} + (T_{\text{quente}} - T_{\text{fria}}) \cdot \frac{y}{L_y}$$

### 6. Força Volumétrica de Kelvin

$$\mathbf{f} = \mu_0 \, M \, \nabla|\mathbf{H}|$$

$$f_x = \mu_0 \, M \, \frac{\partial |\mathbf{H}|}{\partial x}, \qquad f_y = \mu_0 \, M \, \frac{\partial |\mathbf{H}|}{\partial y}$$

### 7. Coeficiente Piromagnético

$$\frac{\partial M}{\partial T} = M_s \, \frac{dL}{d\xi} \, \frac{d\xi}{dT}$$

$$\frac{dL}{d\xi} = \frac{1}{\xi^2} - \frac{1}{\sinh^2(\xi)}$$

$$\frac{d\xi}{dT} = -\frac{\mu_0 \, m \, H}{k_B \, T^2}$$

---

## Parâmetros Físicos Utilizados

| Parâmetro | Símbolo | Valor | Unidade |
|-----------|---------|-------|---------|
| Permeabilidade do vácuo | $\mu_0$ | $1.2566370614359 \times 10^{-6}$ | T·m/A |
| Constante de Boltzmann | $k_B$ | $1.380649 \times 10^{-23}$ | J/K |
| Magnetização de domínio (Fe₃O₄) | $M_d$ | $4.46 \times 10^5$ | A/m |
| Diâmetro da nanopartícula | $d$ | $10$ | nm |
| Fração volumétrica | $\varphi_{\text{vol}}$ | $0.05$ | — |
| Magnetização de saturação | $M_s$ | $2.23 \times 10^4$ | A/m |
| Momento magnético da partícula | $m$ | $2.335 \times 10^{-22}$ | A·m² |
| Temperatura fria (base) | $T_{\text{fria}}$ | $293.15$ | K (20°C) |
| Temperatura quente (topo) | $T_{\text{quente}}$ | $353.15$ | K (80°C) |
| Campo de referência | $H_0$ | $10^4$ | A/m |
| Gradiente de campo | $\alpha$ | $0.5$ | — |
| Dimensão do domínio | $L_x = L_y$ | $0.01$ | m (1 cm) |
| Pontos da grade | $N_x \times N_y$ | $201 \times 201$ | — |

---

## Método Numérico

1. **Discretização**: Diferenças finitas centradas em grade 2D uniforme
2. **Solver**: Relaxação SOR (Successive Over-Relaxation) com $\omega = 1.85$
3. **Acoplamento**: Iteração auto-consistente $\phi \to \mathbf{H} \to M(H,T) \to \text{fonte} \to \phi$
4. **Condições de contorno**: $\phi = 0$ nas fronteiras (Dirichlet homogêneo)
5. **Tolerância SOR**: $10^{-10}$
6. **Tolerância acoplamento**: $10^{-8}$

### Discretização do Laplaciano

$$\nabla^2\phi \approx \frac{\phi_{i+1,j} + \phi_{i-1,j} - 2\phi_{i,j}}{\Delta x^2} + \frac{\phi_{i,j+1} + \phi_{i,j-1} - 2\phi_{i,j}}{\Delta y^2}$$

### Iteração SOR

$$\phi_{i,j}^{(n+1)} = (1-\omega)\,\phi_{i,j}^{(n)} + \omega\,\phi_{i,j}^{\text{GS}}$$

---

## Estrutura do Projeto

```
ModeloMetal/
├── ferrofluido_potencial.f90   # Solver em Fortran
├── modelo_ferrofluido.py       # Solver em Python
├── graficos_ferrofluido.py     # Geração de 15 gráficos
├── README.md                   # Este arquivo
├── graficos/                   # Diretório com os gráficos gerados
│   ├── potencial_magnetico.png
│   ├── campo_magnetico_intensidade.png
│   ├── campo_magnetico_vetores.png
│   ├── magnetizacao.png
│   ├── temperatura.png
│   ├── forca_kelvin.png
│   ├── forca_kelvin_vetores.png
│   ├── perfil_potencial_vertical.png
│   ├── perfil_magnetizacao_vertical.png
│   ├── convergencia.png
│   ├── funcao_langevin.png
│   ├── coeficiente_piromagnetico.png
│   ├── linhas_fluxo.png
│   ├── potencial_3d.png
│   └── comparacao_fortran_python.png
├── potencial_fortran.dat       # Saída Fortran
├── campo_magnetico_fortran.dat
├── magnetizacao_fortran.dat
├── temperatura_fortran.dat
├── forca_kelvin_fortran.dat
├── convergencia_fortran.dat
├── perfil_central_fortran.dat
├── potencial_python.dat        # Saída Python
├── campo_magnetico_python.dat
├── magnetizacao_python.dat
├── temperatura_python.dat
├── forca_kelvin_python.dat
├── piromagnetico_python.dat
├── convergencia_python.dat
├── perfil_central_python.dat
└── resultados_ferrofluido.npz
```

---

## Instruções de Execução

### Pré-requisitos

- **Fortran**: `gfortran` (GNU Fortran)
- **Python 3**: `numpy`, `matplotlib`

### Compilar e Executar Fortran

```bash
cd ModeloMetal/
gfortran -O2 -o ferrofluido ferrofluido_potencial.f90
./ferrofluido
```

### Executar Python

```bash
python3 modelo_ferrofluido.py
```

### Gerar Gráficos

```bash
python3 graficos_ferrofluido.py
```

---

## Saídas Numéricas

Todos os arquivos `.dat` contêm resultados com **13 dígitos de precisão**:
- Fortran: formato `ES22.13E3` (notação científica com 13 algarismos significativos)
- Python: formato `f'{val:.13e}'` (13 casas decimais em notação científica)

---

## Gráficos Gerados

| # | Descrição | Arquivo |
|---|-----------|---------|
| 1 | Mapa de cor do potencial magnético φ(x,y) | `potencial_magnetico.png` |
| 2 | Mapa de cor da intensidade do campo |H|(x,y) | `campo_magnetico_intensidade.png` |
| 3 | Vetores do campo magnético H(x,y) | `campo_magnetico_vetores.png` |
| 4 | Mapa de cor da magnetização M(x,y) | `magnetizacao.png` |
| 5 | Perfil de temperatura estratificado T(x,y) | `temperatura.png` |
| 6 | Intensidade da força de Kelvin |f|(x,y) | `forca_kelvin.png` |
| 7 | Vetores da força de Kelvin | `forca_kelvin_vetores.png` |
| 8 | Perfil de φ na seção central vertical | `perfil_potencial_vertical.png` |
| 9 | Perfil de M e T na seção central | `perfil_magnetizacao_vertical.png` |
| 10 | Curva de convergência do SOR | `convergencia.png` |
| 11 | Função de Langevin L(ξ) e derivada | `funcao_langevin.png` |
| 12 | Coeficiente piromagnético ∂M/∂T | `coeficiente_piromagnetico.png` |
| 13 | Linhas de fluxo magnético | `linhas_fluxo.png` |
| 14 | Superfície 3D do potencial | `potencial_3d.png` |
| 15 | Comparação Fortran vs Python | `comparacao_fortran_python.png` |

---

## Referências

1. Rosensweig, R. E. *Ferrohydrodynamics*. Cambridge University Press, 1985.
2. Odenbach, S. *Magnetoviscous Effects in Ferrofluids*. Springer, 2002.
3. Nkurikiyimfura, I., Wang, Y., Pan, Z. "Heat transfer enhancement by magnetic nanofluids—A review." *Renewable and Sustainable Energy Reviews*, 21, 548–561, 2013.
4. Ganguly, R., Sen, S., Puri, I. K. "Thermomagnetic convection in a square enclosure using a line dipole." *Physics of Fluids*, 16(7), 2228–2236, 2004.

---

*Modelo implementado por Luiz Tiago Wilcke — 2026*
