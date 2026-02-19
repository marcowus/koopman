clc;
clear;
close all;

%% System definition
A = [-1,  0.9, 1.3;
     0.8, -1.1,-0.7;
      0,    0,  -1];
B = [0;0;1];
C = [1,0,2];

QT = diag([15,10,10]);
% QT = diag([])
RT = 2;
% [PT,~,~] = dare(A,B,QT,RT);
% KT = (RT + B'*PT*B)\(B'*PT*A);
KT = dlqr(A,B,QT,RT);
% KT = [1,1,1];

% Q = eye(3);
Q = ones(3,3);
R = 1;
% K = 3*[2,-1,-1.8];  

% Q = -100*ones(3,3);
% R = -0.00001;  
K = [10,10,10];
% X0 = [10;10;5];
X0 =randn(3,1);

N_expert = 1800;    
step = 1800;  
alpha = 1;           

xx = zeros(6, step);  
qr = zeros(1, step);
data_start = 1;      

%% Generate expert data once
xd = zeros(3, N_expert+1);
ud = zeros(1, N_expert);
ed = zeros(1, N_expert);
xd(:,1) = X0;

for i = 1:N_expert+1
    ed(i) = 0.5*rand();
    ud(:,i) = -KT * xd(:,i) + ed(i);
    xd(:,i+1) = A * xd(:,i) + B * ud(i);
end

%% Unified learning loop
x= X0;
u = 0;
K_history = [];
Q_history = [];
error_history=[];
Phi =[];
Omega= [];
xx = [];
qr = [];
hconverged=0;
kconverged = 0;
data =1;
for iter= 1: step
    if norm(K - KT) < 1e-2
        kconverged = 1;
        break;
    end
    if hconverged ==0
        for s=1:step
            zds = [xd(:,s);ud(:,s)];
            zds1 = [xd(:,s+1);ud(:,s+1)-ed(s+1)];

            phi_v = [zds(1)^2; 2*zds(1)*zds(2); 2*zds(1)*zds(3); 2*zds(1)*zds(4);
                     zds(2)^2; 2*zds(2)*zds(3); 2*zds(2)*zds(4);
                     zds(3)^2; 2*zds(3)*zds(4);
                     zds(4)^2];
            phi_w = [zds1(1)^2; 2*zds1(1)*zds1(2); 2*zds1(1)*zds1(3); 2*zds1(1)*zds1(4);
                     zds1(2)^2; 2*zds1(2)*zds1(3); 2*zds1(2)*zds1(4);
                     zds1(3)^2; 2*zds1(3)*zds1(4);
                     zds1(4)^2];
            phi = phi_v - phi_w;
            omega = xd(:,s)'*Q*xd(:,s)+ud(s)'*R*ud(s);

            Phi = [Phi;phi'];
            Omega = [Omega;omega];

            if rank(Phi)==10 
                % vecH = (Phi'*Phi)^(-1)*Phi'*Omega;
                % vecH = pinv(Phi)*Omega;
                vecH = Phi\Omega;
                hconverged = 1;
                H = [vecH(1),  vecH(2),  vecH(3),  vecH(4);
                     vecH(2),  vecH(5),  vecH(6),  vecH(7);
                     vecH(3),  vecH(6),  vecH(8),  vecH(9);
                     vecH(4),  vecH(7),  vecH(9),  vecH(10)];
                Hp = H-[Q,[0;0;0];
                            [0,0,0], R];
                Phi = [];
                Omega =[];
                K = H(4,4)^(-1) * H(4,1:3);
                break;
            end
            
        end
    end
    
    u(:,iter) = -K * x(:,iter);
    x(:,iter+1) = A*x(:,iter) + B* u(:,iter);
    K_history(iter,:) = K;
    H_history(:,:,iter) = H;
    
    theta = (-(-K*x(:,iter+1))'*R*(-K*x(:,iter+1))+[x(:,iter);-K*x(:,iter)]'*Hp*[x(:,iter);-K*x(:,iter)]-[x(:,iter+1);-K*x(:,iter+1)]'*Hp*[x(:,iter+1);-K*x(:,iter+1)]);

    xq = [x(1,iter+1)^2, 2*x(1,iter+1)*x(2,iter+1),2*x(1,iter+1)*x(3,iter+1), x(2,iter+1)^2,2*x(2,iter+1)*x(3,iter+1), x(3,iter+1)^2]';
    xx = [xx, xq];
    qr = [qr, theta];
    
    if hconverged==1 && rank(xx) == 6

        vQ = qr*pinv(xx);
        Q = [vQ(1),vQ(2),vQ(3);
                    vQ(2),vQ(4),vQ(5);
                    vQ(3),vQ(5),vQ(6)];
        hconverged = 0;
        x(:,iter+1) = [10;10;5];
        xx = [];
        qr = [];
        
    end
    Q_history(:,:,iter) = Q;
    error_history(iter) = norm(K-KT);
end

%%
figure;
plot(1:iter, error_history, 'LineWidth',1.5);
xlabel('Iteration');
ylabel('||K - K_T||_2');
grid off;
title('Convergence of Policy Gain Error');
set(gca, 'FontSize', 24); 

%%
Tsim = 100;  

xd_test = X0;
ud_test = zeros(1, Tsim);
for i = 1:Tsim
    ud_test(i) = -KT * xd_test(:,i);
    xd_test(:,i+1) = A * xd_test(:,i) + B * ud_test(i);
end

xtest = X0;
utest = zeros(1, Tsim);
for i = 1:Tsim
    utest(i) = -K * xtest(:,i);
    xtest(:,i+1) = A * xtest(:,i) + B * utest(i);
end

ydtest = C*xd_test;
ytest = C*xtest;

%%
subplot(3,1,1);
plot(0:Tsim-1, xd_test(1,1:Tsim), 'r--', 'LineWidth', 2); hold on;
plot(0:Tsim-1, xtest(1,1:Tsim), 'b-', 'LineWidth', 1.5);
legend('Expert y_1', 'Learner y_1');
xlabel('Time(s)');
ylabel('y_1');
title('Comparison of Expert vs Learner: y_1');
grid on;

% Second subplot: x2
subplot(3,1,2);
plot(0:Tsim-1, xd_test(2,1:Tsim), 'r--', 'LineWidth', 2); hold on;
plot(0:Tsim-1, xtest(2,1:Tsim), 'b-', 'LineWidth', 1.5);
legend('Expert x_2', 'Learner x_2');
xlabel('Time(s)');
ylabel('x_2');
title('Comparison of Expert vs Learner: x_2');
grid on;

% Third subplot (optional example): x3 if you have more data
subplot(3,1,3);
plot(0:Tsim-1, xd_test(3,1:Tsim), 'r--', 'LineWidth', 2); hold on;
plot(0:Tsim-1, xtest(3,1:Tsim), 'b-', 'LineWidth', 1.5);
legend('Expert x_3', 'Learner x_3');
xlabel('Time(s)');
ylabel('x_3');
title('Comparison of Expert vs Learner: x_3');
grid on;


%%
disp((K(:,1) - KT(:,1)) ./ KT(:,1) * 100);

disp((K(:,2) - KT(:,2)) ./ KT(:,2) * 100);

disp((K(:,3) - KT(:,3)) ./ KT(:,3) * 100);