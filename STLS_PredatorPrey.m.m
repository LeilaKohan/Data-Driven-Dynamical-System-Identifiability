% STLS Monte Carlo for Predator-Prey Example (2D)
%
% Model:
%   x'(t) = x - x y
%   y'(t) = x y - y
%
% Main initial condition:
%   x(0) = 1.2
%   y(0) = 0.8
%
% Noise is added only to the state variables x(t) and y(t).
% The derivatives are computed exactly from the governing equations.
%
% The candidate library contains all two-dimensional monomials
% up to total degree 3:
%
%   [1, x, y, x^2, xy, y^2, x^3, x^2y, xy^2, y^3]
%
% Library columns are normalized inside the STLS algorithm.
% The identified coefficients are then converted back to the
% original monomial basis.

clear;
clc;
close all;
rng default;

% 1. Model and time grid

Tend = 50;
dt   = 2e-3;
t    = (0:dt:Tend).';

% Main initial condition used for the Monte Carlo experiment
x0 = 1.2;
y0 = 0.8;

% Predator-prey system
rhs = @(t,z) [z(1) - z(1)*z(2); ...
              z(1)*z(2) - z(2)];

% Accurate numerical solution
opts = odeset('RelTol',1e-12,'AbsTol',1e-12);

[~, Z] = ode45(rhs, t, [x0; y0], opts);

x_true = Z(:,1);
y_true = Z(:,2);

% 2. Clean derivatives from the true governing equations

xdot_true = x_true - x_true.*y_true;
ydot_true = x_true.*y_true - y_true;

% Norms used in the relative derivative errors
norm_xdot = norm(xdot_true,2);
norm_ydot = norm(ydot_true,2);

% 3. Monte Carlo and STLS settings

M        = 1000;
sigma0s  = [0 0.01 0.02 0.05 0.10];
deg      = 3;
stlsIter = 12;
lambdaST = 0.05;

fprintf('================ STLS MONTE CARLO (2D) ================\n');
fprintf(['Model: x''=x-xy, y''=xy-y | IC: (%.1f, %.1f) | ' ...
         'deg=%d | M=%d | dt=%.1e | Tend=%.1f\n\n'], ...
         x0, y0, deg, M, dt, Tend);

% 4. Run STLS Monte Carlo experiment for x' and y'

[ARE_x, omega_x, W_x, Phi_true] = run_monomial_basis_2d( ...
    x_true, y_true, xdot_true, sigma0s, M, ...
    stlsIter, lambdaST, norm_xdot, deg);

[ARE_y, omega_y, W_y, ~] = run_monomial_basis_2d( ...
    x_true, y_true, ydot_true, sigma0s, M, ...
    stlsIter, lambdaST, norm_ydot, deg);

% 5. Summary table for the average relative errors

T_stls = table( ...
    sigma0s(:), ...
    ARE_x(:), ...
    ARE_y(:), ...
    'VariableNames', { ...
    'sigma0', ...
    'ARE_xprime_percent_STLS', ...
    'ARE_yprime_percent_STLS'});

disp('--- Summary: 2D MONOMIAL LIBRARY (STLS) ---');
disp(T_stls);

% 6. True coefficient vectors

% Library ordering:
%
% col 1:  1
% col 2:  x
% col 3:  y
% col 4:  x^2
% col 5:  xy
% col 6:  y^2
% col 7:  x^3
% col 8:  x^2 y
% col 9:  x y^2
% col 10: y^3

P = size(Phi_true,2);

% x' = x - xy
true_w_x = zeros(P,1);
true_w_x(2) = 1;
true_w_x(5) = -1;

% y' = xy - y
true_w_y = zeros(P,1);
true_w_y(3) = -1;
true_w_y(5) = 1;

fprintf('\nTrue coefficients:\n');

fprintf('xprime: ');
disp(true_w_x.');

fprintf('yprime: ');
disp(true_w_y.');

% 7. Average coefficient tables

nSig   = numel(sigma0s);
nCoeff = min(10,P);

omega_x_mat = zeros(nSig,nCoeff);
omega_y_mat = zeros(nSig,nCoeff);

for s = 1:nSig
    omega_x_mat(s,:) = omega_x{s}(1:nCoeff).';
    omega_y_mat(s,:) = omega_y{s}(1:nCoeff).';
end

rowNames = arrayfun( ...
    @(s) sprintf('sigma0=%.2f',s), ...
    sigma0s, ...
    'UniformOutput',false);

varNames = arrayfun( ...
    @(k) sprintf('w%d',k), ...
    0:nCoeff-1, ...
    'UniformOutput',false);

T_coef_x = array2table( ...
    omega_x_mat, ...
    'VariableNames',varNames, ...
    'RowNames',rowNames);

T_coef_y = array2table( ...
    omega_y_mat, ...
    'VariableNames',varNames, ...
    'RowNames',rowNames);

disp('--- Average coefficients for xprime ---');
disp(T_coef_x);

disp('--- Average coefficients for yprime ---');
disp(T_coef_y);


% 12. Save all results

results = struct( ...
    'sigma0',sigma0s, ...
    'deg',deg, ...
    'M',M, ...
    'dt',dt, ...
    'Tend',Tend, ...
    'IC',[x0,y0], ...
    'lambdaST',lambdaST, ...
    'stlsIter',stlsIter, ...
    'ARE_x',ARE_x, ...
    'ARE_y',ARE_y, ...
    'omega_x',{omega_x}, ...
    'omega_y',{omega_y}, ...
    'W_x_lastNoiseLevel',W_x, ...
    'W_y_lastNoiseLevel',W_y, ...
    'T_stls',T_stls, ...
    'Phi_true',Phi_true, ...
    'true_w_x',true_w_x, ...
    'true_w_y',true_w_y, ...
    'T_coef_x',T_coef_x, ...
    'T_coef_y',T_coef_y);

save('STLS_Example3_PredatorPrey_2DMonomial.mat','results');

fprintf('\nResults saved to:\n');
fprintf('STLS_Example3_PredatorPrey_2DMonomial.mat\n');

% ============================================================
% LOCAL FUNCTIONS
% =============================================================

function [ARE,omega_bar,W_last,Phi_true] = ...
    run_monomial_basis_2d( ...
    x_true,y_true,deriv_true,sigma0s,M, ...
    stlsIter,lambdaST,norm_deriv,deg)

    % Construct the noiseless library
    Phi_true = monomial_library_2d(x_true,y_true,deg);

    fprintf('Condition number of Phi = %.3e\n',cond(Phi_true));

    P    = size(Phi_true,2);
    nSig = numel(sigma0s);

    ARE       = zeros(nSig,1);
    omega_bar = cell(nSig,1);

    % W_last stores the coefficient samples corresponding to the
    % final noise level in sigma0s.
    W_last = zeros(P,M);

    for s = 1:nSig

        sigma0 = sigma0s(s);

        eta = zeros(M,1);
        W   = zeros(P,M);

        for i = 1:M

            % Add independent Gaussian noise to both state variables
            x_noisy = x_true + sigma0*randn(size(x_true));
            y_noisy = y_true + sigma0*randn(size(y_true));

            % Construct noisy monomial library
            Phi = monomial_library_2d(x_noisy,y_noisy,deg);

            % Column norms are needed to transform the STLS
            % coefficients back to the original basis
            colNorms = vecnorm(Phi,2,1);
            colNorms(colNorms < 1e-15) = 1;

            % Apply STLS
            w_normalized = stls_classic( ...
                Phi,deriv_true,lambdaST,stlsIter);

            % Convert coefficients back to the original library
            w = w_normalized ./ colNorms.';

            % Fitted derivative
            deriv_fit = Phi*w;

            % Relative derivative error
            eta(i) = norm(deriv_fit-deriv_true,2)/norm_deriv;

            % Store coefficient realization
            W(:,i) = w;
        end

        ARE(s)       = 100*mean(eta);
        omega_bar{s} = mean(W,2);

        if s == nSig
            W_last = W;
        end

        fprintf('sigma0 = %.2f -> ARE = %.4f%%\n', ...
            sigma0,ARE(s));

        fprintf('  Average coefficients: ');
        disp(omega_bar{s}.');
    end
end


function w = stls_classic(Phi,y,lambda,maxIter)
% Sequential Thresholded Least Squares
%
% Phi is normalized columnwise before least squares.
%
% The returned coefficient vector corresponds to the normalized
% library. It is converted to the original basis in the calling
% function.

    [~,P] = size(Phi);

    % Normalize library columns
    colNorms = vecnorm(Phi,2,1);
    colNorms(colNorms < 1e-15) = 1;

    PhiNs = Phi ./ colNorms;

    % Convert the original-basis threshold to the corresponding
    % normalized-coefficient thresholds
    lambdaNormalized = lambda*colNorms.';

    % Initial least-squares estimate
    w = PhiNs\y;

    for iteration = 1:maxIter

        % Keep coefficients that exceed their thresholds
        keep = abs(w) >= lambdaNormalized;

        if ~any(keep)
            w = zeros(P,1);
            break;
        end

        % Refit using only the active terms
        PhiK = PhiNs(:,keep);
        wK   = PhiK\y;

        % Embed active coefficients into full coefficient vector
        w_new = zeros(P,1);
        w_new(keep) = wK;

        % Apply threshold after refitting
        w_new(abs(w_new) < lambdaNormalized) = 0;

        % Stop when the coefficient vector no longer changes
        if norm(w_new-w,2) < 1e-12
            w = w_new;
            break;
        end

        w = w_new;
    end
end


function Phi = monomial_library_2d(x,y,deg)
% Construct all two-dimensional monomials up to total degree deg.
%
% Ordering for deg = 3:
%
%   1, x, y, x^2, xy, y^2, x^3, x^2y, xy^2, y^3

    x = x(:);
    y = y(:);

    if numel(x) ~= numel(y)
        error('x and y must contain the same number of entries.');
    end

    N = numel(x);
    P = (deg+1)*(deg+2)/2;

    Phi = zeros(N,P);

    col = 1;

    for d = 0:deg
        for a = d:-1:0

            b = d-a;

            Phi(:,col) = (x.^a).*(y.^b);

            col = col+1;
        end
    end
end