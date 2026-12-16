clear; clc; rng default

% Model and grid: HIV within-host

% Parameters
par.lambda = 100;      % cells/ml/day
par.d      = 0.01;     % 1/day
par.beta   = 5e-4;     % ml/virion/day
par.delta  = 0.5;      % 1/day
par.p      = 500;      % virions/cell/day
par.c      = 10;       % 1/day

% Initial conditions
x0 = [1e4; 0; 1];

% Time grid
Tend = 50;
dt   = 2e-3;
t    = (0:dt:Tend).';
N    = numel(t);

% True trajectory and CLEAN derivatives

opts = odeset('RelTol',1e-10,'AbsTol',1e-12);

[~, X_true] = ode45(@(tt,xx) hiv_rhs(tt,xx,par), t, x0, opts);        % N x 3

Xdot_true = zeros(N,3);

for k = 1:N
    Xdot_true(k,:) = hiv_rhs(t(k), ...
                             X_true(k,:).', ...
                             par).';
end

% Norms of clean derivatives
norm_Tdot  = norm(Xdot_true(:,1),2);
norm_Tidot = norm(Xdot_true(:,2),2);
norm_Vdot  = norm(Xdot_true(:,3),2);

% Monte Carlo and STLS settings

M         = 1000;
sigma0s   = [0 0.01 0.02 0.05 0.1];

deg       = 3;
stlsIter  = 12;
lambdaST  = 0.0001;

% Build noiseless library

[Phi_true, exps, termStrings] = ...
    monomial_library_3d_totaldeg(X_true,deg);

P = size(Phi_true,2);

fprintf('\n====================================================\n');
fprintf('HIV WITHIN-HOST MODEL: STLS MONTE CARLO\n');
fprintf('Multivariate monomial basis, total degree <= %d\n',deg);
fprintf('Number of library terms = %d\n',P);
fprintf('====================================================\n\n');

disp('Library terms:');
disp(termStrings.');

% Run STLS separately for the three equations

[ARE_T, omega_T, W_T] = run_monomial_basis_hiv( ...
    X_true, ...
    Xdot_true(:,1), ...
    sigma0s, ...
    M, ...
    stlsIter, ...
    lambdaST, ...
    norm_Tdot, ...
    deg, ...
    P);

[ARE_Ti, omega_Ti, W_Ti] = run_monomial_basis_hiv( ...
    X_true, ...
    Xdot_true(:,2), ...
    sigma0s, ...
    M, ...
    stlsIter, ...
    lambdaST, ...
    norm_Tidot, ...
    deg, ...
    P);

[ARE_V, omega_V, W_V] = run_monomial_basis_hiv( ...
    X_true, ...
    Xdot_true(:,3), ...
    sigma0s, ...
    M, ...
    stlsIter, ...
    lambdaST, ...
    norm_Vdot, ...
    deg, ...
    P);

% ARE summary

T_hiv = table( ...
    sigma0s(:), ...
    ARE_T(:), ...
    ARE_Ti(:), ...
    ARE_V(:), ...
    'VariableNames', ...
    {'sigma0', ...
     'ARE_T_percent', ...
     'ARE_Ti_percent', ...
     'ARE_V_percent'});

disp(' ');
disp('--- Summary: HIV STLS ---');
disp(T_hiv);

% Average coefficient tables

nSig   = numel(sigma0s);
nCoeff = min(20,P);

omega_T_mat  = zeros(nSig,nCoeff);
omega_Ti_mat = zeros(nSig,nCoeff);
omega_V_mat  = zeros(nSig,nCoeff);

for s = 1:nSig

    omega_T_mat(s,:) = ...
        omega_T{s}(1:nCoeff).';

    omega_Ti_mat(s,:) = ...
        omega_Ti{s}(1:nCoeff).';

    omega_V_mat(s,:) = ...
        omega_V{s}(1:nCoeff).';

end

rowNames = arrayfun( ...
    @(s) sprintf('sigma0=%.2f',s), ...
    sigma0s, ...
    'UniformOutput',false);

varNames = arrayfun( ...
    @(k) sprintf('w%d',k), ...
    0:nCoeff-1, ...
    'UniformOutput',false);

T_coef_T = array2table( ...
    omega_T_mat, ...
    'VariableNames',varNames, ...
    'RowNames',rowNames);

T_coef_Ti = array2table( ...
    omega_Ti_mat, ...
    'VariableNames',varNames, ...
    'RowNames',rowNames);

T_coef_V = array2table( ...
    omega_V_mat, ...
    'VariableNames',varNames, ...
    'RowNames',rowNames);

disp(' ');
disp('--- Average coefficients for Tdot ---');
disp(T_coef_T);

disp(' ');
disp('--- Average coefficients for Tidot ---');
disp(T_coef_Ti);

disp(' ');
disp('--- Average coefficients for Vdot ---');
disp(T_coef_V);

% True coefficient vectors

idx = @(a,b,c) ...
    find(exps(:,1)==a & ...
         exps(:,2)==b & ...
         exps(:,3)==c,1);

true_w_T  = zeros(P,1);
true_w_Ti = zeros(P,1);
true_w_V  = zeros(P,1);

% Library locations
k1  = idx(0,0,0);     % 1
kT  = idx(1,0,0);     % T
kTi = idx(0,1,0);     % Ti
kV  = idx(0,0,1);     % V
kTV = idx(1,0,1);     % T*V

% Tdot = lambda - d*T - beta*T*V
true_w_T(k1)  = par.lambda;
true_w_T(kT)  = -par.d;
true_w_T(kTV) = -par.beta;

% Tidot = beta*T*V - delta*Ti
true_w_Ti(kTi) = -par.delta;
true_w_Ti(kTV) = par.beta;

% Vdot = p*Ti - c*V
true_w_V(kTi) = par.p;
true_w_V(kV)  = -par.c;

fprintf('\nTrue nonzero coefficients:\n');

fprintf('\nTdot:\n');
fprintf('1   : %.8g\n',true_w_T(k1));
fprintf('T   : %.8g\n',true_w_T(kT));
fprintf('T*V : %.8g\n',true_w_T(kTV));

fprintf('\nTidot:\n');
fprintf('Ti  : %.8g\n',true_w_Ti(kTi));
fprintf('T*V : %.8g\n',true_w_Ti(kTV));

fprintf('\nVdot:\n');
fprintf('Ti  : %.8g\n',true_w_V(kTi));
fprintf('V   : %.8g\n',true_w_V(kV));

% Save results

results = struct( ...
    'par',          par, ...
    'x0',           x0, ...
    't',            t, ...
    'dt',           dt, ...
    'Tend',         Tend, ...
    'deg',          deg, ...
    'M',            M, ...
    'sigma0s',      sigma0s, ...
    'lambdaST',     lambdaST, ...
    'stlsIter',     stlsIter, ...
    'ARE_T',        ARE_T, ...
    'ARE_Ti',       ARE_Ti, ...
    'ARE_V',        ARE_V, ...
    'omega_T',      {omega_T}, ...
    'omega_Ti',     {omega_Ti}, ...
    'omega_V',      {omega_V}, ...
    'W_T',          {W_T}, ...
    'W_Ti',         {W_Ti}, ...
    'W_V',          {W_V}, ...
    'T_hiv',        T_hiv, ...
    'Phi_true',     Phi_true, ...
    'exponents',    exps, ...
    'terms',        {termStrings}, ...
    'true_w_T',     true_w_T, ...
    'true_w_Ti',    true_w_Ti, ...
    'true_w_V',     true_w_V, ...
    'T_coef_T',     T_coef_T, ...
    'T_coef_Ti',    T_coef_Ti, ...
    'T_coef_V',     T_coef_V);

save(sprintf('STLS_HIV_Monomial_Deg%d.mat',deg), ...
     'results');

fprintf('\nResults saved to STLS_HIV_Monomial_Deg%d.mat\n',deg);


% LOCAL FUNCTIONS

function dx = hiv_rhs(~,x,par)

T  = x(1);
Ti = x(2);
V  = x(3);

dT  = par.lambda ...
    - par.d*T ...
    - par.beta*V*T;

dTi = par.beta*V*T ...
    - par.delta*Ti;

dV  = par.p*Ti ...
    - par.c*V;

dx = [dT; dTi; dV];

end


% Monte Carlo STLS


function [ARE,omega_bar,W_cell] = run_monomial_basis_hiv( ...
    X_true, ...
    y_true, ...
    sigma0s, ...
    M, ...
    stlsIter, ...
    lambdaST, ...
    norm_y, ...
    deg, ...
    P)

nSig = numel(sigma0s);

ARE       = zeros(nSig,1);
omega_bar = cell(nSig,1);
W_cell    = cell(nSig,1);

for s = 1:nSig

    sigma0 = sigma0s(s);

    eta = zeros(M,1);
    W   = zeros(P,M);

    for i = 1:M

   
        % State noise ONLY
  

        eps_i = randn(size(X_true));

        X_noisy = ...
            X_true + sigma0*eps_i;

   
        % Library from noisy states
      

        Phi = ...
            monomial_library_3d_totaldeg( ...
            X_noisy,deg);

        % Column norms

        colNorms = vecnorm(Phi,2,1);

        colNorms(colNorms < 1e-15) = 1;

        % STLS on normalized library

        w_scaled = stls_classic( ...
            Phi, ...
            y_true, ...
            lambdaST, ...
            stlsIter);

        % Unscale coefficients

        w = w_scaled ./ colNorms';

        y_fit = Phi*w;

        eta(i) = ...
            norm(y_fit-y_true,2) ...
            / norm_y;

        W(:,i) = w;

    end


    % Monte Carlo averages
   

    ARE(s) = 100*mean(eta);

    omega_bar{s} = mean(W,2);

    W_cell{s} = W;

    fprintf( ...
        'sigma0 = %.2f -> ARE = %.6f%%%%\n', ...
        sigma0, ...
        ARE(s));

    fprintf('Average coefficients: ');

    disp( ...
        omega_bar{s}( ...
        1:min(20,P)).');

end

end


% Sequential Thresholded Least Squares

function w = stls_classic( ...
    Phi, ...
    y, ...
    lambda, ...
    maxIter)

[~,P] = size(Phi);

% Normalize columns

colNorms = vecnorm(Phi,2,1);
colNorms(colNorms < 1e-15) = 1;

PhiNs = Phi ./ colNorms;


lambda = (lambda * colNorms)';


w = PhiNs \ y;


for it = 1:maxIter

    keep = abs(w) >= lambda;

    if ~any(keep)
        w = zeros(P,1);
        break;
    end

    % Refit on active columns

    PhiK = PhiNs(:,keep);
    wK   = PhiK \ y;



    w_new = zeros(P,1);
    w_new(keep) = wK;



    w_new(abs(w_new) < lambda) = 0;



    if norm(w_new-w,2) < 1e-12
        w = w_new;
        break;
    end

    w = w_new;

end

end


% 3D multivariate monomial library

function [Phi,exps,termStrings] = ...
    monomial_library_3d_totaldeg(X,deg)

X = double(X);

if size(X,2) ~= 3
    error('X must have three columns [T, Ti, V].');
end

N = size(X,1);

T  = X(:,1);
Ti = X(:,2);
V  = X(:,3);

% Generate exponent combinations

[A,B,C] = ndgrid(0:deg,0:deg,0:deg);

exps = [A(:),B(:),C(:)];

exps = exps(sum(exps,2)<=deg,:);

% Desired ordering

order = [

0 0 0;      % 1

1 0 0;      % T
0 1 0;      % Ti
0 0 1;      % V

2 0 0;      % T^2
1 1 0;      % T*Ti
1 0 1;      % T*V
0 2 0;      % Ti^2
0 1 1;      % Ti*V
0 0 2;      % V^2

3 0 0;      % T^3
2 1 0;      % T^2*Ti
2 0 1;      % T^2*V
1 1 1;      % T*Ti*V

0 3 0;      % Ti^3
1 2 0;      % T*Ti^2
0 2 1;      % Ti^2*V

0 0 3;      % V^3
1 0 2;      % T*V^2
0 1 2       % Ti*V^2
];

% Apply ordering

pos = zeros(size(exps,1),1);

for k = 1:size(exps,1)

    pos(k) = find( ...
        order(:,1)==exps(k,1) & ...
        order(:,2)==exps(k,2) & ...
        order(:,3)==exps(k,3), ...
        1);

end

[~,idx] = sort(pos);

exps = exps(idx,:);

% Construct library

P = size(exps,1);

Phi = ones(N,P);

for k = 1:P

    a = exps(k,1);
    b = exps(k,2);
    c = exps(k,3);

    if a>0
        Phi(:,k) = Phi(:,k).*T.^a;
    end

    if b>0
        Phi(:,k) = Phi(:,k).*Ti.^b;
    end

    if c>0
        Phi(:,k) = Phi(:,k).*V.^c;
    end

end

varNames = {'T','Ti','V'};

termStrings = cell(P,1);

for k = 1:P

    a = exps(k,:);

    parts = {};

    for j = 1:3

        if a(j)==1

            parts{end+1} = ...
                varNames{j};

        elseif a(j)>1

            parts{end+1} = ...
                sprintf('%s^%d', ...
                varNames{j}, ...
                a(j));

        end

    end

    if isempty(parts)

        termStrings{k} = '1';

    else

        termStrings{k} = ...
            strjoin(parts,'*');

    end

end

end