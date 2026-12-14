% dhTransform: Return a transformation matrix from a set of 4 DH parameters
%
% H = dhTransform(a,d,alpha,theta)
% Return a transformation matrix matching the DH parameters a, d alpha, and
% theta
%
% H = the resultant transformation matrix
%
% a = translation along the x axis
% d = translation along the z axis
% alpha = rotation about the x axis
% theta = rotation about the z axis
%
% Zachary Ruschak
% 10898456
% MEGN544
% Date
function H = dhTransform(a,d,alpha,theta)
    if not (isa(a,'sym') || isa(d,'sym') || isa(alpha,'sym') || isa(theta,'sym'))
        % Initialize all 4 4x4 terms
        term1 = eye(4); term2 = eye(4);
        term3 = eye(4); term4 = eye(4);
        % Insert appropriate translation or rotation into blank 4x4 term
        term1(1:3,4) = [0;0;d];
        term2(1:3,1:3) = rotZ(theta);
        term3(1:3,4) = [a;0;0];
        term4(1:3,1:3) = rotX(alpha);
        % Combine all terms
        H = term1*term2*term3*term4;
    else
        % Initialize all 4 4x4 terms
        term1 = sym(hilb(4)); term2 = sym(hilb(4));
        term3 = sym(hilb(4)); term4 = sym(hilb(4));
        term1(1:4,1:4) = eye(4); term2(1:4,1:4) = eye(4);
        term3(1:4,1:4) = eye(4); term4(1:4,1:4) = eye(4);
        % Insert appropriate translation or rotation into blank 4x4 term
        term1(1:3,4) = [0;0;d];
        term2(1:3,1:3) = rotZ(theta);
        term3(1:3,4) = [a;0;0];
        term4(1:3,1:3) = rotX(alpha);
        % Combine all terms
        H = vpa(term1*term2*term3*term4);
    end
end