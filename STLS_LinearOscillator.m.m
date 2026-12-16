% STLS Monte Carlo for 2D Linear Oscillator with 2D monomial library
%   x'(t) = -y(t),   y'(t) = x(t)
%   ICs: x(0)=1, y(0)=0
%   Noise ONLY in the states x(t), y(t); derivatives are CLEAN
%   Library columns are normalized inside STLS (same method as your 1D code)

clear; clc; rng default

% 1. Model and grid
Tend = 20;
dt   = 2e-3;
t    = (0:dt:Tend).';

% True trajectory and derivatives
x_true    = cos(t);     % satisfies x(0)=1
y_true    = sin(t);     % satisfies y(0)=0
xdot_true = -y_true;    % x' = -y
ydot_true =  x_true;    % y' =  x

% Norms of true derivatives for relative errors
norm_xdot = norm(xdot_true,2);
norm_ydot = norm(ydot_true,2);

% Monte Carlo & STLS settings
M        = 1000;                    % number of realizations
sigma0s  = [0 0.01 0.02 0.05 0.1];   % noise levels
deg      = 3;                       % total degree for 2D monomials
stlsIter = 12;                      % STLS iterations
lambdaST = 0.5;                    % threshold lambda in STLS

% Run Monte Carlo for x' and y' separately
fprintf('=== 2D MONOMIAL basis (total degree %d), STLS ===\n', deg);
fprintf('Model: x''=-y, y''=x | IC: (1,0) | M=%d | dt=%.1e | Tend=%.1f\n\n', M, dt, Tend);

[ARE_x, omega_x, W_x, Phi_true] = run_monomial_basis_2d( ...
    x_true, y_true, xdot_true, sigma0s, M, stlsIter, lambdaST, norm_xdot, deg);

[ARE_y, omega_y, W_y, ~] = run_monomial_basis_2d( ...
    x_true, y_true, ydot_true, sigma0s, M, stlsIter, lambdaST, norm_ydot, deg);

% Summary table for ARE
T_stls = table(sigma0s(:), ARE_x(:), ARE_y(:), ...
    'VariableNames', {'sigma0','ARE_xprime_percent_STLS','ARE_yprime_percent_STLS'});

disp('--- Summary: 2D MONOMIAL (STLS) ---');
disp(T_stls);

% True coefficients for YOUR 2D library ordering:
% d=0: 1
% d=1: x, y
% d=2: x^2, x y, y^2
% ...
% so: x'=-y => coefficient -1 on "y" (col 3)
%     y'= x => coefficient +1 on "x" (col 2)
P = size(Phi_true,2);
true_w_x = zeros(P,1); true_w_x(3) = -1;
true_w_y = zeros(P,1); true_w_y(2) =  1;

fprintf('\nTrue coefficients (first 10 entries):\n');
fprintf('xprime: '); disp(true_w_x(1:min(10,P)).');
fprintf('yprime: '); disp(true_w_y(1:min(10,P)).');

% Average coefficient tables (first 10 coefficients)
nSig   = numel(sigma0s);
nCoeff = min(10,P);

omega_x_mat = zeros(nSig, nCoeff);
omega_y_mat = zeros(nSig, nCoeff);

for s = 1:nSig
    omega_x_mat(s,:) = omega_x{s}(1:nCoeff).';
    omega_y_mat(s,:) = omega_y{s}(1:nCoeff).';
end

rowNames = arrayfun(@(s) sprintf('sigma0=%.2f', s), sigma0s, 'UniformOutput', false);
varNames = arrayfun(@(k) sprintf('w%d',k), 0:nCoeff-1, 'UniformOutput', false);

T_coef_x = array2table(omega_x_mat, 'VariableNames', varNames, 'RowNames', rowNames);
T_coef_y = array2table(omega_y_mat, 'VariableNames', varNames, 'RowNames', rowNames);

disp('--- Avg coefficients for xprime (first 10) ---');
disp(T_coef_x);

disp('--- Avg coefficients for yprime (first 10) ---');
disp(T_coef_y);

% Save results
results = struct( ...
    'sigma0',      sigma0s, ...
    'deg',         deg, ...
    'M',           M, ...
    'dt',          dt, ...
    'Tend',        Tend, ...
    'ARE_x',       ARE_x, ...
    'ARE_y',       ARE_y, ...
    'omega_x',     omega_x, ...
    'omega_y',     omega_y, ...
    'T_stls',      T_stls, ...
    'Phi_true',    Phi_true, ...
    'true_w_x',    true_w_x, ...
    'true_w_y',    true_w_y, ...
    'T_coef_x',    T_coef_x, ...
    'T_coef_y',    T_coef_y );

save('STLS_LinearOscillator_2DMonomial.mat', 'results');
fprintf('Results saved to STLS_LinearOscillator_2DMonomial.mat\n');


% -----------------------
% LOCAL FUNCTIONS
% -----------------------

function [ARE, omega_bar, W, Phi_true] = run_monomial_basis_2d( ...
    x_true, y_true, deriv_true, sigma0s, M, stlsIter, lambdaST, norm_deriv, deg)

    % Library on noiseless state (dimension reference)
    Phi_true = monomial_library_2d(x_true, y_true, deg);
    P        = size(Phi_true, 2);

    nSig      = numel(sigma0s);
    ARE       = zeros(nSig,1);
    omega_bar = cell(nSig,1);

    for s = 1:nSig
        sigma0 = sigma0s(s);

        eta = zeros(M,1);
        W   = zeros(P,M);

        for i = 1:M

            % Add noise to BOTH states
            x_noisy = x_true + sigma0 * randn(size(x_true));
            y_noisy = y_true + sigma0 * randn(size(y_true));

            % Build 2D monomial library on noisy states
            Phi = monomial_library_2d(x_noisy, y_noisy, deg);  % N x P

            % STLS on this realization (same method as your 1D code)
            colNorms = vecnorm(Phi,2,1);
            colNorms(colNorms < 1e-15) = 1;

            w = stls_classic(Phi, deriv_true, lambdaST, stlsIter);
            w = w ./ (colNorms');

            % Fit derivative and compute relative error
            deriv_fit = Phi * w;
            eta(i)    = norm(deriv_fit - deriv_true, 2) / norm_deriv;

            W(:,i) = w;
        end

        ARE(s)       = 100 * mean(eta);
        omega_bar{s} = mean(W,2);

        fprintf('sigma0 = %.2f → ARE = %.4f%%%%\n', sigma0, ARE(s));
        fprintf('  Avg coeffs (first 10): ');
        disp(omega_bar{s}(1:min(10,P)).');
    end
end


function w = stls_classic(Phi, y, lambda, maxIter)
% Same STLS routine as your 1D code (library normalized inside)

    [~, P] = size(Phi);

    colNorms = vecnorm(Phi,2,1);
    colNorms(colNorms < 1e-15) = 1;

    PhiNs  = Phi ./ colNorms;      % normalized design
    lambda = (lambda * colNorms)'; % scaled threshold (same as your 1D code)

    % Initial LS
    w = PhiNs \ y;

    for it = 1:maxIter
        keep = abs(w) >= lambda;

        if ~any(keep)
            w = zeros(P,1);
            break;
        end

        PhiK = PhiNs(:, keep);
        wK   = PhiK \ y;

        w_new       = zeros(P,1);
        w_new(keep) = wK;

        w_new(abs(w_new) < lambda) = 0;

        if norm(w_new - w, 2) < 1e-12
            w = w_new;
            break;
        end

        w = w_new;
    end
end


function Phi = monomial_library_2d(x, y, deg)
% 2D monomials up to total degree deg:
% d=0: 1
% d=1: x, y
% d=2: x^2, x y, y^2
% ...
% ordered by total degree then a descending

    x = x(:); y = y(:);
    N = numel(x);

    P = (deg+1)*(deg+2)/2;
    Phi = zeros(N, P);

    col = 1;
    for d = 0:deg
        for a = d:-1:0
            b = d - a;
            Phi(:, col) = (x.^a) .* (y.^b);
            col = col + 1;
        end
    end
end
