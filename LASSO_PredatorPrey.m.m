%  LASSO Monte Carlo (2D) - Predator-Prey (Lotka-Volterra-like)
%  Model:
%       x' = x - x y
%       y' = x y - y
%
%  - Noise ONLY in the states x(t), y(t); derivatives are CLEAN
%  - Noise model:
%       x_tilde(t) = x(t) + sigma0 * epsx(t),  epsx ~ N(0,1)
%       y_tilde(t) = y(t) + sigma0 * epsy(t),  epsy ~ N(0,1)
%  - Basis: 2D monomials up to total degree deg
% - LASSO: K-fold CV, with OPTIONAL column normalization of Phi
%===========================================================

clear; clc; close all; rng default;

%--------------------------
% Parameters / grid
%--------------------------
x0   = 1.2;
y0   = 0.8;
Tend = 50;
dt   = 2e-3;
t    = (0:dt:Tend).';

deg     = 3;                      
M       = 1000;                   
sigma0s = [0 0.01 0.02 0.05 0.1];  

% LASSO settings
cvFolds     = 10;
numLambda   = 100;
lambdaRatio = 1e-6;


f = @(tt,z) [ z(1) - z(1)*z(2) ; z(1)*z(2) - z(2) ];
opts = odeset('RelTol',1e-12,'AbsTol',1e-12);


[tO, zO] = ode23(f, [t(1) t(end)], [x0; y0], opts);


% Interpolate solution onto the uniform grid t
zO = interp1(tO, zO, t, 'pchip');
x_true = zO(:,1);
y_true = zO(:,2);

% Clean derivative targets (from true states)
xdot_true = x_true - x_true.*y_true;   % x' = x - x y
ydot_true = x_true.*y_true - y_true;   % y' = x y - y

target_xprime = xdot_true;
target_yprime = ydot_true;

norm_xprime = norm(target_xprime, 2);
norm_yprime = norm(target_yprime, 2);


% Parallel pool 

lassoOpts = statset('UseParallel', true);
if isempty(gcp('nocreate'))
    try
        parpool('threads');
    catch
        parpool('local');
    end
end

fprintf('================ LASSO MONTE CARLO (2D) ================\n');
fprintf('Model: x''=x-xy, y''=xy-y | deg=%d | M=%d | dt=%.1e | Tend=%.1f\n', deg, M, dt, Tend);


% Run x' and y' fits

[ARE_x, omega_x, W_x, Phi_true] = run_basis_lasso_parallel_2d( ...
    'xprime', x_true, y_true, target_xprime, norm_xprime, sigma0s, M, ...
    cvFolds, numLambda, lambdaRatio, lassoOpts, deg);

[ARE_y, omega_y, W_y, ~] = run_basis_lasso_parallel_2d( ...
    'yprime', x_true, y_true, target_yprime, norm_yprime, sigma0s, M, ...
    cvFolds, numLambda, lambdaRatio, lassoOpts, deg);


% Summary table

T_lasso = table(sigma0s(:), ARE_x(:), ARE_y(:), ...
    'VariableNames', {'sigma0','ARE_xprime_percent_LASSO','ARE_yprime_percent_LASSO'});

disp('--- LASSO Summary: 2D MONOMIAL ---');
disp(T_lasso);

P = size(Phi_true,2);
true_w_x = zeros(P,1);  true_w_x(2) =  1; true_w_x(5) = -1;
true_w_y = zeros(P,1);  true_w_y(3) = -1; true_w_y(5) =  1;

fprintf('\nTrue coefficients:\n');
fprintf('xprime: '); disp(true_w_x.');
fprintf('yprime: '); disp(true_w_y.');


% Save results

resultsFile = 'predator_prey_LASSO_results.mat';
save(resultsFile, ...
    'x0','y0','sigma0s','deg','M','dt','Tend', ...
    'ARE_x','omega_x','W_x', ...
    'ARE_y','omega_y','W_y', ...
    'Phi_true','T_lasso', ...
    'true_w_x','true_w_y');

fprintf('Results saved to %s\n', resultsFile);


% LOCAL FUNCTIONS


function [ARE, omega_bar, W_cell, Phi_true] = run_basis_lasso_parallel_2d( ...
    basisName, x_true, y_true, target, norm_target, sigma0s, M, ...
    cvFolds, numLambda, lambdaRatio, lassoOpts, deg)

    Phi_true = monomial_library_2d(x_true, y_true, deg);
    P = size(Phi_true, 2);

    ARE       = zeros(numel(sigma0s),1);
    omega_bar = cell(numel(sigma0s),1);
    W_cell    = cell(numel(sigma0s),1);

    for s = 1:numel(sigma0s)
        sigma0 = sigma0s(s);

        eta = zeros(M,1);
        W   = zeros(P,M);

        parfor i = 1:M
            %--------------------------
            % Noise only in states
            %--------------------------
            x_noisy = x_true + sigma0 * randn(size(x_true));
            y_noisy = y_true + sigma0 * randn(size(y_true));

            Phi = monomial_library_2d(x_noisy, y_noisy, deg);   % N x P

            %--------------------------
            % Manual scaling for LASSO 
            %--------------------------
           [PhiNs, ~, sig_phi] = zscore(Phi);
           sig_phi(sig_phi==0) = 1; 


            %--------------------------
            % LASSO with K-fold CV
            %--------------------------
            [B, FitInfo] = lasso(PhiNs, target, ...
                'Alpha', 1, ...
                'CV', cvFolds, ...
                'NumLambda', numLambda, ...
                'LambdaRatio', lambdaRatio, ...
                'Standardize', false, ...
                'Intercept', false, ...
                'Options', lassoOpts);

            % 1SE rule (sparser, more stable than MinMSE)
            idxBestLambda = FitInfo.Index1SE;

            w_scaled = B(:, idxBestLambda);

            % Unscale to match original Phi columns
            w = w_scaled ./ sig_phi';

            
            tolRel = 1e-4;       

           tolAbs = tolRel * max(abs(w));
            S = find(abs(w) > tolAbs);



            w_refit = zeros(P,1);
       
            w_refit(S) = Phi(:,S) \ target;
         

            
            % Relative error
            
            y_fit  = Phi * w_refit;
            eta(i) = norm(y_fit - target, 2) / norm_target;
            W(:,i) = w_refit;
        end

        ARE(s)       = 100 * mean(eta);
        omega_bar{s} = mean(W,2);
        W_cell{s}    = W;


        fprintf('sigma0 = %.2f  -> ARE (%s) = %.4f%%%%\n', sigma0, basisName, ARE(s));
        fprintf('Avg %s coeffs: ', basisName);
        disp(omega_bar{s}.');
    end
end

function Phi = monomial_library_2d(x, y, deg)
% 2D monomials up to total degree deg:
% [x^a y^b] with a+b <= deg, ordered by degree then a descending
%
% d=0: 1
% d=1: x, y
% d=2: x^2, x y, y^2
% ...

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
