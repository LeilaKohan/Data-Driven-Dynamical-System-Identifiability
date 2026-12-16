
% - Model: x' = r x (1 - x/K)
% - Noise ONLY in the state x(t); derivative y = xdot_true is CLEAN
% - Noise model:
%      x_tilde_i(t) = x(t) + sigma0 * eps_i(t),  eps_i(t) ~ N(0,1)
% - Bases:
%     (1) Monomials [1, x, ..., x^deg]
%    
% - Denoising:
%     raw, movmean, gaussian, sgolay; best (smallest state error) is used.
% - LASSO: K-fold CV, with OPTIONAL column normalization of Phi

clear; clc; rng default;

% Parameters 
r  = 2;          % logistic rate
K  = 4;          % carrying capacity
x0 = 0.01;
Tend = 8;
dt   = 2e-3;
t    = (0:dt:Tend).';

deg  = 9;        % polynomial degree (P = deg+1)
M                = 1000;                   % Monte Carlo replicates
sigma0s          = [0 0.01 0.02 0.05 0.1]; 
%doSmoothFeatures = false;


% LASSO settings
cvFolds     = 10;
numLambda   = 100;
lambdaRatio = 1e-6;

% Model 
f = @(x) r*x.*(1 - x/K);
x_true    = K ./ (1 + (K/x0 - 1)*exp(-r*t));
xdot_true = f(x_true);
y         = xdot_true;   % CLEAN derivative target

norm_x_true = norm(x_true,2);
norm_y      = norm(y,2);

% Parallel pool
lassoOpts = statset('UseParallel', true);
if isempty(gcp('nocreate'))
    try
        parpool('threads');
    catch
        parpool('local');
    end
end

fprintf('================ LASSO MONTE CARLO ================\n');

fprintf('\n=== LASSO: MONOMIAL basis [1,x,...,x^%d] ===\n', deg);
[ARE_poly_lasso, omega_poly_lasso, W, Phi] = run_basis_lasso_parallel( ...
    'Monomials', ...
    x_true, y,  norm_y, sigma0s, M, ...
    cvFolds, numLambda, lambdaRatio, lassoOpts, deg);


% Results Summary 
T_poly_lasso = table(sigma0s(:), ARE_poly_lasso(:), ...
    'VariableNames', {'sigma0','ARE_percent_LASSO'});

disp('--- LASSO Summary: MONOMIAL ---');  disp(T_poly_lasso);

% Averaged Coefficients 
P = deg + 1;
poly_lasso_avg = zeros(P,numel(sigma0s));
for s = 1:numel(sigma0s)
    poly_lasso_avg(:,s) = omega_poly_lasso{s};
 
end

% True Coefficients (general r,K)
% Monomials: f(x) = r x (1 - x/K) = r x - (r/K) x^2
true_poly = zeros(P,1);
if deg >= 1, true_poly(2) = r;     end
if deg >= 2, true_poly(3) = -r/K;  end


disp('True monomial coefficients:');
disp(true_poly(1:min(10,P)).');

% Save Results
resultsFile = 'logistic_LASSO_results.mat';
save(resultsFile, 'r','K','sigma0s','deg', ...
    'ARE_poly_lasso','omega_poly_lasso', ...
    'poly_lasso_avg', 'true_poly','T_poly_lasso');
fprintf('Results saved to %s\n', resultsFile);

% LOCAL FUNCTIONS 


function [ARE, omega_bar, W_cell,Phi_true] = run_basis_lasso_parallel(basisName, ...
    x_true, y,  norm_y, sigma0s, M, ...
    cvFolds, numLambda, lambdaRatio, lassoOpts, deg)

    Phi_true = monomial_library(x_true, deg);
    P = size(Phi_true, 2);
    ARE       = zeros(numel(sigma0s),1);
    omega_bar = cell(numel(sigma0s),1);
    W_cell = cell(numel(sigma0s),1);

    for s = 1:numel(sigma0s)
        sigma0 = sigma0s(s);
        eta = zeros(M,1);
        W   = zeros(P,M);

        parfor i = 1:M

            % --- state noise only ---
            % x_tilde_i(t) = x(t) + sigma0 * eps_i(t), eps_i ~ N(0,1)
            eps_i   = randn(size(x_true));
            x_noisy = x_true + sigma0 * eps_i;

            % normalized vs unnormalized 
            Phi = monomial_library(x_noisy, deg);    % N x P

                 % we normalize for lasso
                [PhiNs, ~, sig_phi] = zscore(Phi);
                sig_phi(sig_phi==0) = 1; % safeguard


            % LASSO with K-fold CV (pure LASSO: Alpha = 1)
            [B, FitInfo] = lasso(PhiNs, y, ...
                'Alpha', 1, ...
                'CV', cvFolds, ...
                'NumLambda', numLambda, ...
                'LambdaRatio', lambdaRatio, ...
                'Standardize', false, ...  % we control scaling ourselves, 
                'Intercept', false, ...
                'Options', lassoOpts);

            %idxBestLambda = FitInfo.IndexMinMSE;
            idxBestLambda = FitInfo.Index1SE;
            w_scaled      = B(:,idxBestLambda);   % solution on PhiNs
            
            w = w_scaled./ sig_phi';

            %refit step in Lasso  % we added this refit with lasso term
            %because even with 0 noise level, the ARE was greater than 0
            tolRel = 1e-4; 
            tolAbs = tolRel * max(abs(w));
            S = find(abs(w) > tolAbs);

            % Refit on support
             w_refit = zeros(P,1);
             w_refit(S) = Phi(:,S) \ y;  % OLS


            % Fitted derivative and relative error
            y_fit  = Phi * w_refit;
            eta(i) = norm(y_fit - y,2) / norm_y;
            W(:,i) = w_refit;
        end

        ARE(s)       = 100 * mean(eta);
        omega_bar{s} = mean(W,2);
        W_cell{s} = W;
        fprintf('sigma0 = %.2f → ARE = %.4f%%%%\n', sigma0, ARE(s));
        fprintf('Average %s coefficients: ', basisName);
        disp(omega_bar{s}(1:min(10,P)).');
    end
end



function Phi = monomial_library(x,deg)
    x = x(:); 
    N = numel(x);
    Phi = ones(N,deg+1);
    for j = 1:deg
        Phi(:,j+1) = x.^j;
    end
end

