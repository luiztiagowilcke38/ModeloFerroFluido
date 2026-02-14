!==============================================================================
! MODELO MATEMÁTICO: POTENCIAL MAGNÉTICO DE FERROFLUIDO
!
!
! Autor: Luiz Tiago Wilcke
! Data: 2026-02-14
!
! DESCRIÇÃO:
!   Resolve numericamente o potencial magnético escalar de um ferrofluido
!   (nanopartículas de Fe3O4 em óleo carreador) confinado em domínio 2D,
!   sujeito a estratificação térmica vertical e campo magnético externo
!   não-uniforme.
!
! EQUAÇÕES GOVERNANTES:
!
!   1) Equação de Poisson para o potencial magnético escalar phi:
!      ∇²φ = -μ₀ ∇·M
!      onde M é a magnetização do ferrofluido.
!
!   2) Campo magnético total:
!      H = H_ext - ∇φ
!      H_ext é o campo externo aplicado (não-uniforme).
!
!   3) Magnetização via função de Langevin:
!      M(H,T) = M_s · L(ξ)
!      L(ξ) = coth(ξ) - 1/ξ   (função de Langevin)
!      ξ = μ₀·m·H / (k_B·T)   (parâmetro de Langevin)
!      M_s = φ_vol · M_d       (magnetização de saturação do ferrofluido)
!      M_d = magnetização de domínio do material magnético (Fe3O4)
!      φ_vol = fração volumétrica de partículas magnéticas
!      m = (π/6)·d³·M_d        (momento magnético de uma partícula)
!      d = diâmetro da nanopartícula
!
!   4) Perfil de temperatura estratificado (linear):
!      T(x,y) = T_fria + (T_quente - T_fria) · y / L_y
!      T_fria = temperatura na base (y=0)
!      T_quente = temperatura no topo (y=L_y)
!
!   5) Campo externo com gradiente:
!      H_ext_x(x,y) = 0
!      H_ext_y(x,y) = H_0 · (1 + α·y/L_y)
!      H_0 = intensidade de referência do campo
!      α = parâmetro de gradiente do campo
!
!   6) Força volumétrica de Kelvin:
!      f = μ₀ · (M · ∇)H
!      f_x = μ₀ · M · ∂H/∂x
!      f_y = μ₀ · M · ∂H/∂y
!
!   7) Coeficiente piromagnético:
!      ∂M/∂T = M_s · dL/dξ · dξ/dT
!      dL/dξ = 1/ξ² - 1/sinh²(ξ)  (derivada da função de Langevin)
!      dξ/dT = -μ₀·m·H / (k_B·T²)
!
! MÉTODO NUMÉRICO:
!   - Discretização por diferenças finitas centradas em grade 2D
!   - Solução iterativa SOR (Successive Over-Relaxation)
!   - Iteração auto-consistente: φ → H → M(H,T) → fonte → φ
!   - Condições de contorno: φ = 0 nas fronteiras (Dirichlet)
!
! SAÍDAS (13 dígitos de precisão, formato ES22.13E3):
!   potencial_fortran.dat       - campo φ(x,y)
!   campo_magnetico_fortran.dat - |H|(x,y), Hx(x,y), Hy(x,y)
!   magnetizacao_fortran.dat    - M(x,y)
!   temperatura_fortran.dat     - T(x,y)
!   forca_kelvin_fortran.dat    - |f|(x,y), fx(x,y), fy(x,y)
!   convergencia_fortran.dat    - resíduo vs iteração
!   perfil_central_fortran.dat  - perfis na seção central x = L_x/2
!==============================================================================

program ferrofluido_potencial
   implicit none

   ! ==== Constantes Físicas ====
   ! μ₀ = permeabilidade magnética do vácuo [T·m/A]
   double precision, parameter :: mu0 = 1.2566370614359d-6
   ! k_B = constante de Boltzmann [J/K]
   double precision, parameter :: kB = 1.380649d-23
   ! π
   double precision, parameter :: pi = 3.1415926535898d0

   ! ==== Parâmetros do Ferrofluido (Fe3O4 em óleo carreador) ====
   ! M_d = magnetização de domínio do Fe3O4 [A/m]
   double precision, parameter :: Md = 4.46d5
   ! d_p = diâmetro da nanopartícula [m] (10 nm)
   double precision, parameter :: dp = 10.0d-9
   ! φ_vol = fração volumétrica de partículas magnéticas
   double precision, parameter :: phi_vol = 0.05d0
   ! M_s = magnetização de saturação do ferrofluido [A/m]
   ! M_s = φ_vol · M_d
   double precision, parameter :: Ms = phi_vol * Md
   ! m_part = momento magnético de uma partícula [A·m²]
   ! m = (π/6)·d³·M_d
   double precision, parameter :: m_part = (pi / 6.0d0) * dp**3 * Md

   ! ==== Parâmetros do Domínio ====
   ! L_x, L_y = dimensões do domínio [m]
   double precision, parameter :: Lx = 0.01d0   ! 1 cm
   double precision, parameter :: Ly = 0.01d0   ! 1 cm
   ! Nx, Ny = número de pontos na grade
   integer, parameter :: Nx = 201
   integer, parameter :: Ny = 201

   ! ==== Parâmetros Térmicos (Estratificação) ====
   ! T_fria = temperatura na base y=0 [K]
   double precision, parameter :: T_fria = 293.15d0   ! 20°C
   ! T_quente = temperatura no topo y=Ly [K]
   double precision, parameter :: T_quente = 353.15d0  ! 80°C

   ! ==== Parâmetros do Campo Magnético Externo ====
   ! H_0 = intensidade de referência do campo [A/m]
   double precision, parameter :: H0 = 1.0d4  ! 10 kA/m
   ! alpha_grad = parâmetro de gradiente do campo (adimensional)
   double precision, parameter :: alpha_grad = 0.5d0

   ! ==== Parâmetros Numéricos ====
   ! omega_sor = fator de relaxação SOR (1 < ω < 2 para sobre-relaxação)
   double precision, parameter :: omega_sor = 1.85d0
   ! tol = tolerância de convergência
   double precision, parameter :: tol = 1.0d-10
   ! max_iter_poisson = iterações máximas do SOR por ciclo
   integer, parameter :: max_iter_poisson = 5000
   ! max_iter_acoplamento = iterações de acoplamento auto-consistente
   integer, parameter :: max_iter_acoplamento = 50
   ! tol_acoplamento = tolerância para convergência do acoplamento
   double precision, parameter :: tol_acoplamento = 1.0d-8

   ! ==== Variáveis de grade ====
   double precision :: dx, dy
   double precision :: x(Nx), y(Ny)

   ! ==== Campos ====
   double precision :: phi(Nx, Ny)        ! Potencial magnético escalar
   double precision :: phi_old(Nx, Ny)    ! Potencial da iteração anterior
   double precision :: Temp(Nx, Ny)       ! Campo de temperatura
   double precision :: Hx(Nx, Ny)         ! Componente x do campo magnético
   double precision :: Hy_campo(Nx, Ny)   ! Componente y do campo magnético
   double precision :: Hmag(Nx, Ny)       ! Magnitude do campo magnético
   double precision :: Mag(Nx, Ny)        ! Magnetização
   double precision :: Mx(Nx, Ny)         ! Componente x da magnetização
   double precision :: My(Nx, Ny)         ! Componente y da magnetização
   double precision :: fonte(Nx, Ny)      ! Termo fonte: -μ₀ ∇·M
   double precision :: fx(Nx, Ny)         ! Componente x da força de Kelvin
   double precision :: fy_forca(Nx, Ny)   ! Componente y da força de Kelvin
   double precision :: fmag(Nx, Ny)       ! Magnitude da força de Kelvin

   ! ==== Variáveis auxiliares ====
   integer :: i, j, iter, iter_acopl
   double precision :: xi_lang, lang_val, dlang_val
   double precision :: dMdx, dMdy, dHdx, dHdy
   double precision :: residuo, residuo_max, phi_novo
   double precision :: diff_acopl, diff_max_acopl
   double precision :: Hext_x, Hext_y, dphidx, dphidy
   double precision :: H_local, T_local

   ! Vetores para armazenar convergência
   integer, parameter :: max_conv = 100000
   double precision :: conv_residuo(max_conv)
   integer :: conv_iter(max_conv)
   integer :: n_conv

   ! ==== Inicialização ====
   write(*,*) '============================================================'
   write(*,*) ' MODELO DE POTENCIAL MAGNÉTICO DE FERROFLUIDO'
   write(*,*) ' COM ESTRATIFICAÇÃO TÉRMICA E GRADIENTE DE CAMPO'
   write(*,*) ' Autor: Luiz Tiago Wilcke'
   write(*,*) '============================================================'
   write(*,*)

   ! Espaçamento da grade
   ! dx = L_x / (N_x - 1), dy = L_y / (N_y - 1)
   dx = Lx / dble(Nx - 1)
   dy = Ly / dble(Ny - 1)

   write(*,'(A,I5,A,I5)') ' Grade: ', Nx, ' x ', Ny
   write(*,'(A,ES14.6,A,ES14.6,A)') ' Dominio: ', Lx*1.0d3, ' mm x ', Ly*1.0d3, ' mm'
   write(*,'(A,ES14.6,A)') ' dx = dy = ', dx*1.0d6, ' um'
   write(*,'(A,ES14.6,A)') ' Ms = ', Ms, ' A/m'
   write(*,'(A,ES14.6,A)') ' m_part = ', m_part, ' A.m^2'
   write(*,'(A,F8.2,A,F8.2,A)') ' T_fria = ', T_fria, ' K, T_quente = ', T_quente, ' K'
   write(*,'(A,ES14.6,A)') ' H0 = ', H0, ' A/m'
   write(*,'(A,F6.3)') ' alpha_grad = ', alpha_grad
   write(*,'(A,F6.3)') ' omega_SOR = ', omega_sor
   write(*,*)

   ! Coordenadas da grade
   do i = 1, Nx
      x(i) = dble(i - 1) * dx
   end do
   do j = 1, Ny
      y(j) = dble(j - 1) * dy
   end do

   ! Campo de temperatura estratificado (Eq. 4)
   ! T(x,y) = T_fria + (T_quente - T_fria) · y / L_y
   do j = 1, Ny
      do i = 1, Nx
         Temp(i, j) = T_fria + (T_quente - T_fria) * y(j) / Ly
      end do
   end do

   ! Condição inicial: φ = 0 em todo o domínio
   phi = 0.0d0
   phi_old = 0.0d0
   fonte = 0.0d0
   n_conv = 0

   ! ===========================================================
   ! LAÇO DE ACOPLAMENTO AUTO-CONSISTENTE
   ! Iteração: φ → H → M(H,T) → fonte → φ
   ! ===========================================================
   write(*,*) 'Iniciando iteração auto-consistente...'
   write(*,*)

   do iter_acopl = 1, max_iter_acoplamento

      ! --- Passo 1: Calcular campo magnético H = H_ext - ∇φ ---
      ! (Eq. 2 e 5)
      do j = 1, Ny
         do i = 1, Nx
            ! Campo externo com gradiente (Eq. 5):
            ! H_ext_x = 0
            ! H_ext_y = H_0 · (1 + α · y/L_y)
            Hext_x = 0.0d0
            Hext_y = H0 * (1.0d0 + alpha_grad * y(j) / Ly)

            ! Gradiente de φ por diferenças finitas centradas:
            ! ∂φ/∂x ≈ (φ(i+1,j) - φ(i-1,j)) / (2·dx)
            ! ∂φ/∂y ≈ (φ(i,j+1) - φ(i,j-1)) / (2·dy)
            if (i > 1 .and. i < Nx) then
               dphidx = (phi(i+1, j) - phi(i-1, j)) / (2.0d0 * dx)
            else if (i == 1) then
               dphidx = (phi(2, j) - phi(1, j)) / dx
            else
               dphidx = (phi(Nx, j) - phi(Nx-1, j)) / dx
            end if

            if (j > 1 .and. j < Ny) then
               dphidy = (phi(i, j+1) - phi(i, j-1)) / (2.0d0 * dy)
            else if (j == 1) then
               dphidy = (phi(i, 2) - phi(i, 1)) / dy
            else
               dphidy = (phi(i, Ny) - phi(i, Ny-1)) / dy
            end if

            ! H = H_ext - ∇φ  (Eq. 2)
            Hx(i, j) = Hext_x - dphidx
            Hy_campo(i, j) = Hext_y - dphidy

            ! |H| = sqrt(Hx² + Hy²)
            Hmag(i, j) = sqrt(Hx(i, j)**2 + Hy_campo(i, j)**2)
         end do
      end do

      ! --- Passo 2: Calcular magnetização M(H,T) via Langevin ---
      ! (Eq. 3)
      do j = 1, Ny
         do i = 1, Nx
            H_local = Hmag(i, j)
            T_local = Temp(i, j)

            ! Parâmetro de Langevin: ξ = μ₀·m·H / (k_B·T)
            if (H_local > 1.0d-10) then
               xi_lang = mu0 * m_part * H_local / (kB * T_local)
            else
               xi_lang = 0.0d0
            end if

            ! Função de Langevin: L(ξ) = coth(ξ) - 1/ξ
            ! Para ξ pequeno (ξ < 0.01): L(ξ) ≈ ξ/3 - ξ³/45
            ! (expansão de Taylor para evitar divisão por zero)
            if (xi_lang < 1.0d-4) then
               lang_val = xi_lang / 3.0d0 - xi_lang**3 / 45.0d0
            else
               lang_val = 1.0d0 / tanh(xi_lang) - 1.0d0 / xi_lang
            end if

            ! M = M_s · L(ξ)
            Mag(i, j) = Ms * lang_val

            ! Componentes da magnetização (M paralelo a H):
            ! M_x = M · H_x/|H|, M_y = M · H_y/|H|
            if (H_local > 1.0d-10) then
               Mx(i, j) = Mag(i, j) * Hx(i, j) / H_local
               My(i, j) = Mag(i, j) * Hy_campo(i, j) / H_local
            else
               Mx(i, j) = 0.0d0
               My(i, j) = 0.0d0
            end if
         end do
      end do

      ! --- Passo 3: Calcular termo fonte: -μ₀ ∇·M ---
      ! fonte(i,j) = -μ₀ · (∂Mx/∂x + ∂My/∂y)
      ! Discretização por diferenças finitas centradas:
      ! ∂Mx/∂x ≈ (Mx(i+1,j) - Mx(i-1,j)) / (2·dx)
      ! ∂My/∂y ≈ (My(i,j+1) - My(i,j-1)) / (2·dy)
      do j = 2, Ny - 1
         do i = 2, Nx - 1
            dMdx = (Mx(i+1, j) - Mx(i-1, j)) / (2.0d0 * dx)
            dMdy = (My(i, j+1) - My(i, j-1)) / (2.0d0 * dy)
            fonte(i, j) = -mu0 * (dMdx + dMdy)
         end do
      end do

      ! --- Passo 4: Resolver ∇²φ = fonte por SOR ---
      ! Discretização de Laplaciano por diferenças finitas centradas:
      ! ∇²φ ≈ (φ(i+1,j) + φ(i-1,j) - 2φ(i,j))/dx²
      !      + (φ(i,j+1) + φ(i,j-1) - 2����(i,j))/dy²
      !
      ! Rearranjando para iteração de Gauss-Seidel:
      ! φ_new(i,j) = [φ(i+1,j)/dx² + φ(i-1,j)/dx²
      !             + φ(i,j+1)/dy² + φ(i,j-1)/dy²
      !             - fonte(i,j)] / [2/dx² + 2/dy²]
      !
      ! SOR: φ(i,j) = (1-ω)·φ_old(i,j) + ω·φ_new(i,j)

      phi_old = phi

      do iter = 1, max_iter_poisson
         residuo_max = 0.0d0

         do j = 2, Ny - 1
            do i = 2, Nx - 1
               phi_novo = ((phi(i+1,j) + phi(i-1,j)) / dx**2 &
                  + (phi(i,j+1) + phi(i,j-1)) / dy**2 &
                  - fonte(i,j)) / (2.0d0/dx**2 + 2.0d0/dy**2)

               ! Aplicar SOR
               phi_novo = (1.0d0 - omega_sor) * phi(i,j) + omega_sor * phi_novo

               ! Calcular resíduo
               residuo = abs(phi_novo - phi(i,j))
               if (residuo > residuo_max) residuo_max = residuo

               phi(i,j) = phi_novo
            end do
         end do

         ! Armazenar convergência
         n_conv = n_conv + 1
         if (n_conv <= max_conv) then
            conv_iter(n_conv) = n_conv
            conv_residuo(n_conv) = residuo_max
         end if

         ! Verificar convergência
         if (residuo_max < tol) exit
      end do

      ! Verificar convergência do acoplamento
      ! diff = max|φ_new - φ_old| / max|φ_new|
      diff_max_acopl = 0.0d0
      do j = 1, Ny
         do i = 1, Nx
            diff_acopl = abs(phi(i,j) - phi_old(i,j))
            if (diff_acopl > diff_max_acopl) diff_max_acopl = diff_acopl
         end do
      end do

      write(*,'(A,I3,A,ES12.5,A,I5,A,ES12.5)') &
         ' Acoplamento iter ', iter_acopl, &
         ': diff_phi = ', diff_max_acopl, &
         ', Poisson iters = ', min(iter, max_iter_poisson), &
         ', residuo = ', residuo_max

      if (diff_max_acopl < tol_acoplamento .and. iter_acopl > 1) then
         write(*,*)
         write(*,'(A,I3,A)') ' Convergência atingida em ', iter_acopl, ' iterações de acoplamento.'
         exit
      end if

   end do

   ! ===========================================================
   ! CALCULAR CAMPOS FINAIS
   ! ===========================================================
   write(*,*)
   write(*,*) 'Calculando campos finais...'

   ! Recalcular H e M com φ final
   do j = 1, Ny
      do i = 1, Nx
         Hext_x = 0.0d0
         Hext_y = H0 * (1.0d0 + alpha_grad * y(j) / Ly)

         if (i > 1 .and. i < Nx) then
            dphidx = (phi(i+1, j) - phi(i-1, j)) / (2.0d0 * dx)
         else if (i == 1) then
            dphidx = (phi(2, j) - phi(1, j)) / dx
         else
            dphidx = (phi(Nx, j) - phi(Nx-1, j)) / dx
         end if

         if (j > 1 .and. j < Ny) then
            dphidy = (phi(i, j+1) - phi(i, j-1)) / (2.0d0 * dy)
         else if (j == 1) then
            dphidy = (phi(i, 2) - phi(i, 1)) / dy
         else
            dphidy = (phi(i, Ny) - phi(i, Ny-1)) / dy
         end if

         Hx(i, j) = Hext_x - dphidx
         Hy_campo(i, j) = Hext_y - dphidy
         Hmag(i, j) = sqrt(Hx(i, j)**2 + Hy_campo(i, j)**2)

         H_local = Hmag(i, j)
         T_local = Temp(i, j)

         if (H_local > 1.0d-10) then
            xi_lang = mu0 * m_part * H_local / (kB * T_local)
         else
            xi_lang = 0.0d0
         end if

         if (xi_lang < 1.0d-4) then
            lang_val = xi_lang / 3.0d0 - xi_lang**3 / 45.0d0
         else
            lang_val = 1.0d0 / tanh(xi_lang) - 1.0d0 / xi_lang
         end if

         Mag(i, j) = Ms * lang_val

         if (H_local > 1.0d-10) then
            Mx(i, j) = Mag(i, j) * Hx(i, j) / H_local
            My(i, j) = Mag(i, j) * Hy_campo(i, j) / H_local
         else
            Mx(i, j) = 0.0d0
            My(i, j) = 0.0d0
         end if
      end do
   end do

   ! Calcular força de Kelvin (Eq. 6):
   ! f_x = μ₀ · M · ∂|H|/∂x
   ! f_y = μ₀ · M · ∂|H|/∂y
   do j = 2, Ny - 1
      do i = 2, Nx - 1
         dHdx = (Hmag(i+1, j) - Hmag(i-1, j)) / (2.0d0 * dx)
         dHdy = (Hmag(i, j+1) - Hmag(i, j-1)) / (2.0d0 * dy)

         fx(i, j) = mu0 * Mag(i, j) * dHdx
         fy_forca(i, j) = mu0 * Mag(i, j) * dHdy
         fmag(i, j) = sqrt(fx(i, j)**2 + fy_forca(i, j)**2)
      end do
   end do
   ! Fronteiras da força
   fx(1,:) = fx(2,:)
   fx(Nx,:) = fx(Nx-1,:)
   fx(:,1) = fx(:,2)
   fx(:,Ny) = fx(:,Ny-1)
   fy_forca(1,:) = fy_forca(2,:)
   fy_forca(Nx,:) = fy_forca(Nx-1,:)
   fy_forca(:,1) = fy_forca(:,2)
   fy_forca(:,Ny) = fy_forca(:,Ny-1)
   fmag(1,:) = fmag(2,:)
   fmag(Nx,:) = fmag(Nx-1,:)
   fmag(:,1) = fmag(:,2)
   fmag(:,Ny) = fmag(:,Ny-1)

   ! ===========================================================
   ! EXPORTAR RESULTADOS COM 13 DÍGITOS DE PRECISÃO
   ! Formato: ES22.13E3 (notação científica, 13 dígitos significativos)
   ! ===========================================================
   write(*,*) 'Exportando resultados...'

   ! --- Potencial magnético ---
   open(unit=10, file='potencial_fortran.dat', status='replace')
   write(10, '(A)') '# x [m]                      y [m]                      phi [T.m]'
   do j = 1, Ny
      do i = 1, Nx
         write(10, '(ES22.13E3, 1X, ES22.13E3, 1X, ES22.13E3)') x(i), y(j), phi(i,j)
      end do
      write(10, *)
   end do
   close(10)

   ! --- Campo magnético ---
   open(unit=11, file='campo_magnetico_fortran.dat', status='replace')
   write(11, '(A)') '# x [m]                      y [m]                      |H| [A/m]' // &
      '                  Hx [A/m]                  Hy [A/m]'
   do j = 1, Ny
      do i = 1, Nx
         write(11, '(5(ES22.13E3, 1X))') x(i), y(j), Hmag(i,j), Hx(i,j), Hy_campo(i,j)
      end do
      write(11, *)
   end do
   close(11)

   ! --- Magnetização ---
   open(unit=12, file='magnetizacao_fortran.dat', status='replace')
   write(12, '(A)') '# x [m]                      y [m]                      M [A/m]' // &
      '                   Mx [A/m]                  My [A/m]'
   do j = 1, Ny
      do i = 1, Nx
         write(12, '(5(ES22.13E3, 1X))') x(i), y(j), Mag(i,j), Mx(i,j), My(i,j)
      end do
      write(12, *)
   end do
   close(12)

   ! --- Temperatura ---
   open(unit=13, file='temperatura_fortran.dat', status='replace')
   write(13, '(A)') '# x [m]                      y [m]                      T [K]'
   do j = 1, Ny
      do i = 1, Nx
         write(13, '(ES22.13E3, 1X, ES22.13E3, 1X, ES22.13E3)') x(i), y(j), Temp(i,j)
      end do
      write(13, *)
   end do
   close(13)

   ! --- Força de Kelvin ---
   open(unit=14, file='forca_kelvin_fortran.dat', status='replace')
   write(14, '(A)') '# x [m]                      y [m]                      |f| [N/m3]' // &
      '                 fx [N/m3]                 fy [N/m3]'
   do j = 1, Ny
      do i = 1, Nx
         write(14, '(5(ES22.13E3, 1X))') x(i), y(j), fmag(i,j), fx(i,j), fy_forca(i,j)
      end do
      write(14, *)
   end do
   close(14)

   ! --- Convergência ---
   open(unit=15, file='convergencia_fortran.dat', status='replace')
   write(15, '(A)') '# iteracao                    residuo'
   do i = 1, min(n_conv, max_conv)
      write(15, '(I10, 1X, ES22.13E3)') conv_iter(i), conv_residuo(i)
   end do
   close(15)

   ! --- Perfil central (x = Lx/2) ---
   open(unit=16, file='perfil_central_fortran.dat', status='replace')
   write(16, '(A)') '# y [m]           T [K]          phi [T.m]       ' // &
      '|H| [A/m]       M [A/m]         |f| [N/m3]'
   i = (Nx + 1) / 2  ! índice central
   do j = 1, Ny
      write(16, '(6(ES22.13E3, 1X))') y(j), Temp(i,j), phi(i,j), &
         Hmag(i,j), Mag(i,j), fmag(i,j)
   end do
   close(16)

   ! ===========================================================
   ! RESUMO DOS RESULTADOS
   ! ===========================================================
   write(*,*)
   write(*,*) '============================================================'
   write(*,*) ' RESUMO DOS RESULTADOS'
   write(*,*) '============================================================'
   write(*,'(A,ES22.13E3)') ' phi_max   = ', maxval(phi)
   write(*,'(A,ES22.13E3)') ' phi_min   = ', minval(phi)
   write(*,'(A,ES22.13E3)') ' |H|_max   = ', maxval(Hmag)
   write(*,'(A,ES22.13E3)') ' |H|_min   = ', minval(Hmag)
   write(*,'(A,ES22.13E3)') ' M_max     = ', maxval(Mag)
   write(*,'(A,ES22.13E3)') ' M_min     = ', minval(Mag)
   write(*,'(A,ES22.13E3)') ' |f|_max   = ', maxval(fmag)
   write(*,'(A,ES22.13E3)') ' T_min     = ', minval(Temp)
   write(*,'(A,ES22.13E3)') ' T_max     = ', maxval(Temp)
   write(*,*)
   write(*,*) 'Arquivos gerados:'
   write(*,*) '  potencial_fortran.dat'
   write(*,*) '  campo_magnetico_fortran.dat'
   write(*,*) '  magnetizacao_fortran.dat'
   write(*,*) '  temperatura_fortran.dat'
   write(*,*) '  forca_kelvin_fortran.dat'
   write(*,*) '  convergencia_fortran.dat'
   write(*,*) '  perfil_central_fortran.dat'
   write(*,*)
   write(*,*) 'Simulação concluída com sucesso!'
   write(*,*) '============================================================'

end program ferrofluido_potencial
