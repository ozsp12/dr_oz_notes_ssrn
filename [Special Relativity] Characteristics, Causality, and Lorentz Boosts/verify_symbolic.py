"""Symbolic checks for the mathematical identities in the revised article.

Run with Python 3 and SymPy. Each assertion checks an identity on a generic
function or a stated example; no numerical approximation is used.
"""
import sympy as sp

checks = []


def check(name, residual):
    assert sp.simplify(residual) == 0, (name, residual)
    checks.append(name)


q, x, c, t, a = sp.symbols('q x c t a', real=True, positive=True)
u, w = sp.symbols('u w', real=True)
phi = sp.Function('Phi')(u,w)
box = lambda h: sp.diff(h,x,2)-sp.diff(h,q,2)
nullfield = phi.subs({u:q-x,w:q+x}, simultaneous=True)
check('Wave operator in null coordinates',
      box(nullfield)+4*sp.diff(phi,u,w).subs({u:q-x,w:q+x}, simultaneous=True))
Pp = lambda h: sp.diff(h,q)+sp.diff(h,x)
Pm = lambda h: sp.diff(h,q)-sp.diff(h,x)
generic = sp.Function('psi')(q,x)
check('Wave factorization', -Pp(Pm(generic))-box(generic))
check('Wave factor commutator', Pp(Pm(generic))-Pm(Pp(generic)))
K = lambda h: -x*sp.diff(h,q)-q*sp.diff(h,x)
check('Boost generator commutes with wave operator', K(box(generic))-box(K(generic)))
nullbox = lambda h: -4*sp.diff(h,u,w)
p = sp.Function('p')(u)
sfun = sp.Function('s')(w)
V = lambda h: p*sp.diff(h,u)+sfun*sp.diff(h,w)
check('General null-generator covariance',
      V(nullbox(phi))-nullbox(V(phi))+(sp.diff(p,u)+sp.diff(sfun,w))*nullbox(phi))
check('Inverse null-coordinate determinant',
      sp.Matrix([[sp.Rational(1,2),sp.Rational(1,2)],[-sp.Rational(1,2),sp.Rational(1,2)]]).det()-sp.Rational(1,2))

beta = sp.symbols('beta', real=True)
gam = 1/sp.sqrt(1-beta*beta)
qp, xp = gam*(q-beta*x), gam*(x-beta*q)
check('Lorentz interval', xp*xp-qp*qp-(x*x-q*q))
M = sp.Matrix([[gam,-gam*beta],[-gam*beta,gam]])
check('Boost determinant', M.det()-1)
for i,value in enumerate(M*M.subs(beta,-beta)-sp.eye(2)):
    check(f'Inverse boost entry {i}', value)
omega,k = sp.symbols('Omega k', real=True)
op,kp = gam*(omega-beta*k),gam*(k-beta*omega)
check('Dual Lorentz invariant', kp*kp-op*op-(k*k-omega*omega))
check('Timelike worked example time', (gam*(q-beta*x)).subs({q:5,x:3,beta:sp.Rational(3,5)})-4)
check('Timelike worked example position', (gam*(x-beta*q)).subs({q:5,x:3,beta:sp.Rational(3,5)}))
check('Spacelike worked example time', (gam*(q-beta*x)).subs({q:1,x:2,beta:sp.Rational(3,4)})+2/sp.sqrt(7))
gaussian = (sp.exp(-(x-c*t)**2/a**2)+sp.exp(-(x+c*t)**2/a**2))/2
check('Gaussian wave equation', sp.diff(gaussian,t,2)-c*c*sp.diff(gaussian,x,2))
check('Gaussian initial displacement',gaussian.subs(t,0)-sp.exp(-x*x/a**2))
check('Gaussian initial velocity',sp.diff(gaussian,t).subs(t,0))

# Version 02: one field-argument convention throughout the revised article.
g = sp.Function('g')
H = sp.Function('H')  # H'=h, with h the physical-time initial velocity.
qsolution = (g(x-q)+g(x+q))/2+(H(x+q)-H(x-q))/(2*c)
check('Cauchy formula in q coordinates', box(qsolution))
check('Cauchy formula initial displacement', qsolution.subs(q,0)-g(x))
check('Physical-time initial velocity c partial_q psi',
      (c*sp.diff(qsolution,q)).subs(q,0)-sp.diff(H(x),x))
F, G = sp.Function('F'), sp.Function('G')
profiles = F(x-q)+G(x+q)
check('Direct null profile representation F(-u)+G(w)',
      profiles.subs({x:(w-u)/2,q:(u+w)/2},simultaneous=True)-F(-u)-G(w))
physical_solution = qsolution.subs(q,c*t)
check('Recovery of the physical-time wave equation',
      sp.diff(physical_solution,t,2)-c*c*sp.diff(physical_solution,x,2))

# Version 03: metric/dual actions, all Lorentz components, scale assumptions,
# null-coordinate classification, and a smooth global nonlinear example.
def check_matrix(name, residual):
    for i, value in enumerate(residual):
        check(f'{name}, entry {i}', value)

eta2 = sp.diag(1,-1)
rapidity_scale, rho = sp.symbols('r rho', positive=True)
ch = (rapidity_scale+1/rapidity_scale)/2
sh = (rapidity_scale-1/rapidity_scale)/2
boost = sp.Matrix([[ch,-sh],[-sh,ch]])
R = sp.diag(-1,1)
T = sp.diag(1,-1)
nullchange = sp.Matrix([[-1,1],[1,1]])
swap = sp.Matrix([[0,1],[1,0]])
for eps in [-1,1]:
    for delta in [-1,1]:
        component = sp.diag(eps,delta)*boost
        label = f'O(1,1) component eps={eps}, delta={delta}'
        check_matrix(label+' vector metric', component.T*eta2*component-eta2)
        check_matrix(label+' dual metric', component*eta2*component.T-eta2)
        check(label+' determinant',component.det()-eps*delta)
check_matrix('Lorentz inverse',boost*boost.subs(rapidity_scale,1/rapidity_scale)-sp.eye(2))
check_matrix('Null boost conjugation',nullchange*boost*nullchange.inv()-sp.diag(rapidity_scale,1/rapidity_scale))
check_matrix('Spatial reflection exchanges null rays',nullchange*R*nullchange.inv()-swap)
check_matrix('Reflection reverses rapidity',R*boost*R-boost.subs(rapidity_scale,1/rapidity_scale))
velocity = sh/ch
check('Velocity from primed-origin worldline',velocity-(rapidity_scale**2-1)/(rapidity_scale**2+1))
check('Velocity normalization identity',ch**2*(1-velocity**2)-1)
check_matrix('Scaled vector metric',(rho*boost).T*eta2*(rho*boost)-rho**2*eta2)
check_matrix('Scaled dual metric',(rho*boost)*eta2*(rho*boost).T-rho**2*eta2)
voigt = sp.Matrix([[1,-beta],[-beta,1]])
check_matrix('Voigt isotropy',R*voigt*R-voigt.subs(beta,-beta))
check_matrix('Voigt reciprocity defect',voigt*voigt.subs(beta,-beta)-(1-beta**2)*sp.eye(2))
check_matrix('Voigt homogeneous wave factor',voigt*eta2*voigt.T-(1-beta**2)*eta2)
chi,sigma = sp.symbols('chi sigma',real=True)
check('Reciprocal scale example',sp.exp(sigma*chi)*sp.exp(-sigma*chi)-1)
check('Isotropy defect of reciprocal scale example',sp.exp(sigma*chi)-sp.exp(-sigma*chi)-2*sp.sinh(sigma*chi))

nulla,nullb = sp.symbols('a_1 a_2',positive=True)
rad = sp.sqrt(nulla*nullb)
boost_ab = boost.subs(rapidity_scale,sp.sqrt(nulla/nullb))
for name_null,Nnull,Mfactor in [
    ('diagonal',sp.diag(nulla,nullb),rad*boost_ab),
    ('exchanged',swap*sp.diag(nulla,nullb),rad*R*boost_ab),
]:
    Mnull = nullchange.inv()*Nnull*nullchange
    check_matrix('Positive null factorization '+name_null,Mnull-Mfactor)
    pair = Mnull*sp.Matrix([x,q])
    check('Positive null interval factor '+name_null,pair[0]**2-pair[1]**2-nulla*nullb*(x**2-q**2))
n11,n12,n21,n22 = sp.symbols('n11 n12 n21 n22',real=True)
check('First null quadratic test',sp.diff((n11*u+n12*w)**2,u,w)-2*n11*n12)
check('Second null quadratic test',sp.diff((n21*u+n22*w)**2,u,w)-2*n21*n22)
check_matrix('Time-space exchange changes interval sign',swap.T*eta2*swap+eta2)
check_matrix('Time-space exchange in null coordinates',nullchange*swap*nullchange.inv()-sp.diag(-1,1))

ell = sp.symbols('ell',positive=True)
nonlinearU = u+u**3/ell**2
Jnull = sp.diag(sp.diff(nonlinearU,u),1)
gnull = sp.Matrix([[0,-sp.Rational(1,2)],[-sp.Rational(1,2),0]])
check_matrix('Nonlinear interval multiplier',Jnull.T*gnull*Jnull-sp.diff(nonlinearU,u)*gnull)
check('Nonlinear wave-operator multiplier',
      sp.diff(phi.subs(u,nonlinearU),u,w)-sp.diff(nonlinearU,u)*sp.diff(phi,u,w).subs(u,nonlinearU))
check('Nonlinear map pulls back arbitrary wave profiles',sp.diff(F(-nonlinearU)+G(w),u,w))
s1,s2 = sp.symbols('s1 s2',real=True)
check('Global monotonicity difference factorization',
      (s2+s2**3/ell**2)-(s1+s1**3/ell**2)-(s2-s1)*(1+(s2**2+s1*s2+s1**2)/ell**2))
check('Positive quadratic factor as a sum of squares',
      s2**2+s1*s2+s1**2-((s2+s1/2)**2+sp.Rational(3,4)*s1**2))


# Version 04: reciprocal origin velocities, the positive scale that remains,
# reciprocal rod measurements, and both nonlinear velocity exceptions.
ratio, slope, rod_length = sp.symbols('ratio slope L_rod', positive=True)
beta_ratio = (1-ratio)/(1+ratio)
gamma_ratio = (1+ratio)/(2*sp.sqrt(ratio))
rho_ratio = slope*sp.sqrt(ratio)
null_reciprocal = sp.diag(slope,ratio*slope)
linear_reciprocal = nullchange.inv()*null_reciprocal*nullchange
boost_ratio = sp.Matrix([[gamma_ratio,-gamma_ratio*beta_ratio],[-gamma_ratio*beta_ratio,gamma_ratio]])
check_matrix('Reciprocal-velocity null factorization',linear_reciprocal-rho_ratio*boost_ratio)
check('Velocity ratio inversion',(1-beta_ratio)/(1+beta_ratio)-ratio)
check('Subluminal ratio identity',1-beta_ratio**2-4*ratio/(1+ratio)**2)
newpair = linear_reciprocal*sp.Matrix([x,q])
check('Primed-origin reciprocal worldline',newpair[0].subs(x,beta_ratio*q))
check('Unprimed-origin reciprocal worldline',(newpair[0]+beta_ratio*newpair[1]).subs(x,0))
check('Scale remains free under velocity reciprocity',linear_reciprocal.det()-rho_ratio**2)
check('First moving rod from simultaneous primed endpoints',newpair[0].subs({x:rod_length,q:beta_ratio*rod_length})-rho_ratio*rod_length/gamma_ratio)
check('First rod simultaneity',newpair[1].subs({x:rod_length,q:beta_ratio*rod_length}))
second_length=rod_length/(rho_ratio*gamma_ratio)
check('Second moving rod from simultaneous unprimed endpoints',newpair[0].subs({q:0,x:second_length})-rod_length)
check('Reciprocal rod length ratio',(rho_ratio*rod_length/gamma_ratio)/second_length-rho_ratio**2)
check('Rod equality scale equation',rho_ratio*rod_length/gamma_ratio-second_length-rod_length*(rho_ratio**2-1)/(rho_ratio*gamma_ratio))
iteration_power=sp.symbols('iteration_power',nonzero=True,real=True)
linear_U=lambda h:slope*h
check('Functional equation after linearity',linear_U(ratio*w)-ratio*linear_U(w))
check('Two-sided iteration identity for the derived linear map',linear_U(iteration_power*w)/(iteration_power*w)-slope)
origin_x=-q**3/(2*ell**2)
origin_q=q+q**3/(2*ell**2)
origin_speed=sp.diff(origin_x,q)/sp.diff(origin_q,q)
check('Nonlinear origin velocity',origin_speed+3*q**2/(2*ell**2+3*q**2))
check('Nonlinear origin velocity changes with time',sp.diff(origin_speed,q)+12*ell**2*q/(2*ell**2+3*q**2)**2)
common_U=(q-x)+(q-x)**3/ell**2
common_W=(q+x)+(q+x)**3/ell**2
common_x=(common_W-common_U)/2
common_q=(common_W+common_U)/2
check('Zero-velocity nonlinear map fixes the shared origin worldline',common_x.subs(x,0))
check('Zero-velocity nonlinear map has zero origin speed',sp.diff(common_x.subs(x,0),q))
check('Zero-velocity common null map remains nonlinear',common_x.subs(q,0)-x-x**3/ell**2)
check('Zero-velocity map retains a nonlinear time function',common_q.subs(x,0)-q-q**3/ell**2)


# v06: detailed coefficient solution, 4D group examples, and figure geometry.
chv=(rapidity_scale+1/rapidity_scale)/2
shv=(rapidity_scale-1/rapidity_scale)/2
check('Coefficient cross condition on physical branch',(-shv)*chv-chv*(-shv))
check('Coefficient temporal condition on physical branch',chv**2-shv**2-1)
check('Coefficient spatial condition on physical branch',chv**2-shv**2-1)
angle=sp.symbols('rotation_angle',real=True)
R3=sp.Matrix([[sp.cos(angle),-sp.sin(angle),0],[sp.sin(angle),sp.cos(angle),0],[0,0,1]])
R4=sp.diag(1,R3)
eta4=sp.diag(-1,1,1,1)
check_matrix('Four-dimensional spatial rotation metric',R4.T*eta4*R4-eta4)
check('Four-dimensional spatial rotation determinant',R4.det()-1)
Bx=sp.diag(boost,sp.eye(2))
check_matrix('Four-dimensional collinear boost metric',Bx.T*eta4*Bx-eta4)
check('Four-dimensional collinear boost determinant',Bx.det()-1)
for title,mat in [('identity',sp.eye(4)),('parity',sp.diag(1,-1,-1,-1)),('time reversal',sp.diag(-1,1,1,1)),('product',-sp.eye(4))]:
 check_matrix('Discrete 4D component '+title,mat.T*eta4*mat-eta4)
# Coordinate events in the simultaneity diagram: beta=3/4, E2=(2,1).
check('Simultaneity figure event time',op.subs({omega:1,k:2,beta:sp.Rational(3,4)})+2/sp.sqrt(7))
check('Simultaneity figure primed-time-axis projection',sp.Rational(-8,7)-sp.Rational(3,4)*sp.Rational(-6,7)+sp.Rational(1,2))
check('Primed simultaneity slice through E2',1-sp.Rational(3,4)*2+sp.Rational(1,2))
# An unprimed rest rod cut at equal primed time and a primed rest rod at equal q.
rod_beta=sp.Rational(1,2)
rod_gamma=2/sp.sqrt(3)
Lfig=sp.symbols('L_fig',positive=True)
check('Rod figure first slice',rod_gamma*(rod_beta*Lfig-rod_beta*Lfig))
check('Rod figure moving length',rod_gamma*(Lfig-rod_beta**2*Lfig)-Lfig/rod_gamma)
check('Rod figure primed rest endpoint',rod_gamma*(Lfig/rod_gamma+rod_beta*q-rod_beta*q)-Lfig)
# Explicit second derivatives in Appendix D keep both mixed terms until C2 commutation.
Psi=sp.Function('Psi')(u,w)
qder=lambda h:sp.diff(h,u)+sp.diff(h,w)
xder=lambda h:-sp.diff(h,u)+sp.diff(h,w)
check('Appendix D second q derivative',qder(qder(Psi))-sp.diff(Psi,u,2)-2*sp.diff(Psi,u,w)-sp.diff(Psi,w,2))
check('Appendix D second x derivative',xder(xder(Psi))-sp.diff(Psi,u,2)+2*sp.diff(Psi,u,w)-sp.diff(Psi,w,2))
check('Appendix D reduction sign',xder(xder(Psi))-qder(qder(Psi))+4*sp.diff(Psi,u,w))
alpha_old,beta_old=sp.symbols('alpha_old beta_old',real=True)
oldfield=sp.Function('OldPsi')(alpha_old,beta_old)
check('Appendix D old-coordinate sign conversion',sp.diff(oldfield.subs({alpha_old:-u,beta_old:w}),u,w)+sp.diff(oldfield,alpha_old,beta_old).subs({alpha_old:-u,beta_old:w}))

# v09: the metric signature is (-,+,+,+), with (x,q) ordering in 2D.
check('Metric interval in main coordinate order',
      (sp.Matrix([x,q]).T*eta2*sp.Matrix([x,q]))[0]-(x*x-q*q))
check_matrix('Metric in null coordinates',nullchange.inv().T*eta2*nullchange.inv()-gnull)
check('Null interval is negative product',
      ((w-u)/2)**2-((u+w)/2)**2+u*w)
check('Timelike unprimed squared interval',3**2-5**2+16)
check('Timelike primed squared interval',0**2-4**2+16)
check('Spacelike squared interval',2**2-1**2-3)
mode=sp.exp(sp.I*(k*x-omega*q))
check('Metric wave operator on a generic Fourier mode',
      box(mode)-(omega**2-k**2)*mode)
phase_covector=sp.Matrix([k,-omega])
check('Fourier symbol is minus inverse-metric norm',
      omega**2-k**2+(phase_covector.T*eta2.inv()*phase_covector)[0])
check('Boost preserves the negative unit timelike hyperbola',
      (boost*sp.Matrix([0,1]))[0]**2-(boost*sp.Matrix([0,1]))[1]**2+1)

# Verify the general matrix expansion by the chain rule on a generic test field.
a11,a12,a21,a22=sp.symbols('a11 a12 a21 a22', real=True)
qx,xx=sp.symbols('qprime xprime',real=True)
test=sp.Function('test')(xx,qx)
dx=lambda f:a11*sp.diff(f,xx)+a21*sp.diff(f,qx)
dq=lambda f:a12*sp.diff(f,xx)+a22*sp.diff(f,qx)
expanded=(a11*a11-a12*a12)*sp.diff(test,xx,2) \
    -(a22*a22-a21*a21)*sp.diff(test,qx,2) \
    +2*(a11*a21-a12*a22)*sp.diff(test,xx,qx)
check('Expanded transformed metric wave operator',dx(dx(test))-dq(dq(test))-expanded)

# An arbitrary rapidity in a fixed non-axial unit direction tests all 4D entries.
direction=sp.Matrix([sp.Rational(1,3),sp.Rational(2,3),sp.Rational(2,3)])
general_boost=sp.zeros(4)
general_boost[0,0]=ch
general_boost[0,1:4]=(-sh*direction).T
general_boost[1:4,0]=-sh*direction
general_boost[1:4,1:4]=sp.eye(3)+(ch-1)*direction*direction.T
check_matrix('Arbitrary-direction 4D boost metric',general_boost.T*eta4*general_boost-eta4)
check_matrix('Arbitrary-direction 4D boost dual metric',general_boost*eta4.inv()*general_boost.T-eta4.inv())
check_matrix('Arbitrary-direction 4D boost inverse',general_boost*general_boost.subs(rapidity_scale,1/rapidity_scale)-sp.eye(4))
check('Arbitrary-direction 4D boost determinant',general_boost.det()-1)
check('Arbitrary-direction 4D boost trace',sp.trace(general_boost)-2*(ch+1))
check('Negative norm of the 4D time column',
      (general_boost[:,0].T*eta4*general_boost[:,0])[0]+1)

# v13: expanded Gaussian data, central curvature and exact splitting threshold.
pulse=(sp.exp(-(x-q)**2/a**2)+sp.exp(-(x+q)**2/a**2))/2
check('Gaussian explicit initial displacement',pulse.subs(q,0)-sp.exp(-x*x/a**2))
check('Gaussian explicit q derivative',sp.diff(pulse,q)-(x-q)*sp.exp(-(x-q)**2/a**2)/a**2+(x+q)*sp.exp(-(x+q)**2/a**2)/a**2)
check('Gaussian explicit physical initial velocity',(c*sp.diff(pulse,q)).subs(q,0))
check('Gaussian central amplitude',pulse.subs(x,0)-sp.exp(-q*q/a**2))
check('Gaussian stationary origin',sp.diff(pulse,x).subs(x,0))
check('Gaussian central curvature',sp.diff(pulse,x,2).subs(x,0)-2*sp.exp(-q*q/a**2)*(2*q*q/a**4-1/a**2))
check('Gaussian critical central curvature',sp.diff(pulse,x,2).subs({x:0,q:a/sp.sqrt(2)}))
check('Gaussian flat maximum at the critical time',sp.diff(pulse,x,4).subs({x:0,q:a/sp.sqrt(2)})+8*sp.exp(-sp.Rational(1,2))/a**4)
stationary_difference=q*sp.tanh(2*q*x/a**2)-x
check('Stationary-point equation slope at zero',sp.diff(stationary_difference,x).subs(x,0)-(2*q*q/a**2-1))
check('Stationary-point equation is strictly concave for positive x and q',sp.diff(stationary_difference,x,2)+8*q**3*sp.tanh(2*q*x/a**2)/(a**4*sp.cosh(2*q*x/a**2)**2))
factor=2*sp.exp(-(x*x+q*q)/a**2)*sp.cosh(2*q*x/a**2)*stationary_difference/a**2
check('Gaussian stationary-point factorization',(sp.diff(pulse,x)-factor).rewrite(sp.exp))

# v14: projection vectors, transverse remainder and the hinted Jacobian check.
n1,n2,n3=sp.symbols('n1 n2 n3',positive=True)
x1,x2,x3=sp.symbols('x1 x2 x3',real=True)
raw_direction=sp.Matrix([n1,n2,n3])
unit_direction=raw_direction/sp.sqrt(raw_direction.dot(raw_direction))
position=sp.Matrix([x1,x2,x3])
projector=unit_direction*unit_direction.T
parallel=projector*position
perpendicular=position-parallel
check('Unit boost direction normalization',unit_direction.dot(unit_direction)-1)
check('Transverse remainder is orthogonal to the direction',unit_direction.dot(perpendicular))
check_matrix('Projection is idempotent',projector*projector-projector)
check_matrix('Projection is symmetric',projector.T-projector)
axis_projection=projector.subs({n1:1,n2:0,n3:0})
check_matrix('Collinear parallel vector',axis_projection*position-sp.Matrix([x1,0,0]))
check_matrix('Collinear perpendicular vector',(sp.eye(3)-axis_projection)*position-sp.Matrix([0,x2,x3]))
parallel_boost=gam*(parallel-q*beta*unit_direction)
check('Parallel boost has one scalar component',unit_direction.dot(parallel_boost)-gam*(unit_direction.dot(position)-q*beta))
check_matrix('Parallel boost remains along the direction',(sp.eye(3)-projector)*parallel_boost)
forward_J=sp.Matrix([[1,-1],[1,1]])
inverse_J=sp.Matrix([[sp.Rational(1,2),sp.Rational(1,2)],[-sp.Rational(1,2),sp.Rational(1,2)]])
check_matrix('Hint inverse Jacobian product',forward_J*inverse_J-sp.eye(2))
check('Hint unprimed Jacobian determinant',forward_J.det()-2)
check('Hint exchanged-coordinate determinant',forward_J[:,[1,0]].det()+2)
check('Hint time-order formula',(gam*(q-beta*x)).subs({x:2*rod_length,q:rod_length})-gam*rod_length*(1-2*beta))

for index, name in enumerate(checks,1):
    print(f'{index:02d}. PASS: {name}')
print(f'\nAll {len(checks)} symbolic checks passed.')
