% STLS Monte Carlo for logistic ODE with monomial library and denoising
% - No Chebyshev
% - No column normalization of Phi
% - No scaling/unscaling of w
%   x'(t) = f(x) = r x (1 - x/K)

clear; clc; rng default

% 1. Model and grid
r  = 2;
K  = 4;
f  = @(x) r*x.*(1 - x/K);   
x0 = 0.01;
Tend = 8;
dt   = 2e-3;
t    = (0:dt:Tend).';

% True trajectory and derivative
x_true    = K ./ (1 + (K/x0 - 1)*exp(-r*t));
xdot_true = f(x_true);

% Precompute norm of true derivative for relative errors
norm_xdot = norm(xdot_true,2);

% Monte Carlo & STLS settings
M         = 1000;                    % number of realizations
sigma0s   = [0 0.01 0.02 0.05 0.1];    % noise levels
deg       = 9;                       % degree → n+1 features
stlsIter  = 12;                      % algorithm iterations (Algorithm 1)
lambdaST  = 0.08;                     % threshold λ in STLS
Phi_true = monomial_library(x_true, deg);
% Run Monte Carlo for monomial library
fprintf('=== MONOMIAL basis [1,x,...,x^%d], STLS ===\n', deg);

[ARE_mono, omega_mono, W] = run_monomial_basis( ...
    x_true, xdot_true, sigma0s, M, stlsIter, lambdaST, ...
    norm_xdot, deg);

fprintf('Expected monomial coefficients ~ [0, 2, -0.5, 0, 0, 0, 0, 0, 0, 0]\n\n');

% Summary table for ARE
T_mono = table(sigma0s(:), ARE_mono(:), ...
    'VariableNames', {'sigma0','ARE_percent'});

disp('--- Summary: MONOMIAL  ---');
disp(T_mono);

% Average coefficient table (first 10 coefficients)
nSig   = numel(sigma0s);
nCoeff = 10;

omega_mono_mat = zeros(nSig, nCoeff);

for s = 1:nSig
    omega_mono_mat(s,:) = omega_mono{s}(1:nCoeff).';
end

rowNames = arrayfun(@(s) sprintf('sigma0=%.2f', s), sigma0s, ...
    'UniformOutput', false);

varNames = arrayfun(@(k) sprintf('w%d',k), 0:nCoeff-1, ...
    'UniformOutput', false);

T_mono_coef = array2table(omega_mono_mat, ...
    'VariableNames', varNames, ...
    'RowNames', rowNames);

disp('--- Monomial average coefficients ---');
disp(T_mono_coef);

% Save results
results = struct( ...
    'sigma0',        sigma0s, ...
    'ARE_mono',      ARE_mono, ...
    'omega_mono',    omega_mono, ...
    'T_mono_coef',   T_mono_coef);

save('STLS_Logistic_Monomial.mat', 'results');


%  LOCAL FUNCTIONS


function [ARE, omega_bar, W] = run_monomial_basis( ...
    x_true, xdot_true, sigma0s, M, stlsIter, lambdaST, ...
    norm_xdot, deg)

    % Build library from noiseless state just to get dimension
    Phi_true = monomial_library(x_true, deg);
    P        = size(Phi_true, 2);   % number of features

    nSig      = numel(sigma0s);
    ARE       = zeros(nSig,1);
    omega_bar = cell(nSig,1);


    for s = 1:nSig
        sigma0 = sigma0s(s);

        eta = zeros(M,1);   % relative derivative errors
        W   = zeros(P,M);   % coefficient samples

        for i = 1:M

            % --- Add noise to state: \tilde{x}_i(t) ---
            eps_i   = randn(size(x_true));       % ε_i(t)
            x_noisy = x_true + sigma0 * eps_i;   % \tilde{x}_i(t)


            Phi = monomial_library(x_noisy, deg);   % N x P           

            colNorms = vecnorm(Phi,2,1);
            colNorms(colNorms < 1e-15) = 1;
            % --- STLS (Algorithm 1; no ridge term here) columns are normalized---
            w = stls_classic(Phi, xdot_true, lambdaST, stlsIter);
            w = w./(colNorms');
          

            %  Derivative fit error (relative) ---
            xdot_fit = Phi * w;
            eta(i)   = norm(xdot_fit - xdot_true,2) / norm_xdot;

            W(:,i) = w;
        end

        % Aggregate statistics for this sigma0
        ARE(s)       = 100 * mean(eta);
        omega_bar{s} = mean(W,2);

        % Print summary for this sigma0
        fprintf('sigma0 = %.2f → ARE = %.4f%%%%\n', sigma0, ARE(s));
        fprintf('  Average coefficients: ');
        disp(omega_bar{s}(1:min(10,end)).');
    end
end


function w = stls_classic(Phi, y, lambda, maxIter)
% Sequential Thresholded Least Squares (STLS) implementing Algorithm 1.
% Solves:  min ||y - Phi w||_2^2  with iterative thresholding.
%
%   Initial guess:    solve (Phi^T Phi) w = Phi^T y
%   Loop:
%     - set entries with |w_j| < lambda to 0
%     - delete corresponding columns of Phi
%     - resolve reduced system

    [~, P] = size(Phi);

            colNorms = vecnorm(Phi,2,1);
            colNorms(colNorms < 1e-15) = 1;
            PhiNs = Phi ./ colNorms;                %normalized design
            
           lambda = (lambda * colNorms)';
    % Initial least-squares solution
    % Equivalent to (Phi^T Phi) w = Phi^T y
    w = PhiNs \ y;

    for it = 1:maxIter
        % Indices of coefficients above threshold
        keep = abs(w) >= lambda;

        if ~any(keep)
            % All coefficients below threshold; return zero vector
            w = zeros(P,1);
            break;
        end

        % Restrict Phi and recompute LS solution on active set
        PhiK = PhiNs(:, keep);      % N x (#active)
        wK   = PhiK \ y;          % LS on active set

        % Re-embed into full coefficient vector
        w_new       = zeros(P,1);
        w_new(keep) = wK;

        % Apply thresholding again (optional but consistent with Algorithm 1)
        w_new(abs(w_new) < lambda) = 0;

        % If nothing changes, we can stop early
        if norm(w_new - w, 2) < 1e-12
            w = w_new;
            break;
        end

        w = w_new;
    end
end


function Phi = monomial_library(x, deg)
% Monomial library: [1, x, x^2, ..., x^deg]
    x = x(:);
    N = numel(x);
    Phi = ones(N, deg+1);
    for j = 1:deg
        Phi(:, j+1) = x.^j;
    end
end
