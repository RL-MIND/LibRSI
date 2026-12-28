"""CPU DynMeanBO: Eq. (8) decaying Gaussian prior mean + exact Matérn GP/EI.

Independent NumPy/SciPy port; no upstream Ax/BoTorch packages are installed.
Inputs and priors are in the unit hypercube; objectives are maximized.
"""
import math
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import qmc


def prior_mean(x, center, sigma, n, n_initial, decay=1., amplitude=1., offset=0.):
    x, center, sigma = map(lambda v: np.asarray(v, dtype=float), (x, center, sigma))
    if (not np.all(np.isfinite(x)) or not np.all(np.isfinite(center))
            or not np.all(np.isfinite(sigma)) or np.any(sigma <= 0)
            or not math.isfinite(decay) or decay <= 0):
        raise ValueError('Nonfinite prior or nonpositive decay/scale')
    density = np.exp(-.5 * np.sum(((x-center)/sigma)**2, axis=-1)
                     - np.log(sigma * math.sqrt(2*math.pi)).sum())
    return math.exp(-decay*max(0, n-n_initial)) * (amplitude*density+offset)


def initial_design(center, sigma, count, rho, seed):
    center, sigma = np.asarray(center), np.asarray(sigma)
    if not 0 <= rho <= 1 or count < 1:
        raise ValueError('Invalid initial design')
    rng = np.random.default_rng(seed)
    k = int(math.floor(count*rho))
    points = []
    # Rejection sampling implements a Gaussian restricted to the bounded space.
    for _ in range(k):
        for attempt in range(10000):
            x = rng.normal(center, sigma)
            if np.all((0 <= x) & (x <= 1)):
                points.append(x); break
        else: raise ValueError('Prior sampling did not reach bounded space')
    if count-k:
        sobol = qmc.Sobol(len(center), scramble=True, seed=seed)
        points.extend(sobol.random_base2(int(math.ceil(math.log2(max(1,count-k)))) )[:count-k])
    return np.asarray(points)


def kernel(x, z, length, variance):
    dist = np.sqrt(np.sum(((np.asarray(x)[:,None,:]-np.asarray(z)[None,:,:])/length)**2, axis=-1))
    d = math.sqrt(5)*dist
    return variance*(1+d+d*d/3)*np.exp(-d)


class DynamicGP:
    def __init__(self, x, y, center, sigma, n_initial, decay=1., amplitude=1., offset=0.):
        self.x, y = np.asarray(x, float), np.asarray(y, float)
        if self.x.ndim != 2 or y.shape != (len(self.x),) or not len(y) or not np.all(np.isfinite(y)):
            raise ValueError('Aligned finite observations required')
        if not np.all(np.isfinite(self.x)) or np.any((self.x<0)|(self.x>1)):
            raise ValueError('Observations outside unit space')
        self.prior = (center, sigma, len(y), n_initial, decay, amplitude, offset)
        self.y_mean, self.y_scale = float(y.mean()), max(float(y.std()), 1e-3)
        self.y = (y-self.y_mean)/self.y_scale
        residual = self.y-self.mean(self.x)
        d = self.x.shape[1]
        def factor(theta):
            length, var, noise = np.exp(theta[:d]), math.exp(theta[d]), math.exp(theta[d+1])
            k = kernel(self.x, self.x, length, var) + np.eye(len(y))*noise
            return length, var, noise, cho_factor(k, lower=True)
        def nll(theta):
            try:
                *_, cf = factor(theta)
                return .5*residual@cho_solve(cf,residual)+np.log(np.diag(cf[0])).sum()+len(y)*.5*math.log(2*math.pi)
            except (ValueError,np.linalg.LinAlgError): return 1e100
        start = np.log([.3]*d+[1.,1e-4])
        fit = minimize(nll,start,method='L-BFGS-B',bounds=[(-4.,1.)]*d+[(-6.,6.),(-16.,-2.)])
        theta = fit.x if np.isfinite(fit.fun) and fit.fun < nll(start) else start
        self.length, self.variance, self.noise, self.cf = factor(theta)
        self.alpha = cho_solve(self.cf,residual)

    def mean(self,x): return prior_mean(x,*self.prior)

    def posterior(self,x):
        x=np.atleast_2d(x)
        k=kernel(x,self.x,self.length,self.variance)
        mu=self.mean(x)+k@self.alpha
        var=np.maximum(self.variance-np.sum(k*cho_solve(self.cf,k.T).T,axis=1),1e-12)
        return mu,np.sqrt(var)

    def acquisition(self,x,kind='ei',beta=2.):
        mu,sd=self.posterior(x)
        if kind=='ucb': return mu+math.sqrt(beta)*sd
        if kind!='ei': raise ValueError('Only EI/UCB supported')
        gain=mu-float(self.y.max());z=gain/sd
        return gain*ndtr(z)+sd*np.exp(-.5*z*z)/math.sqrt(2*math.pi)

    def propose(self,seed,kind='ei'):
        pts=qmc.Sobol(self.x.shape[1],scramble=True,seed=seed).random_base2(10)
        values=self.acquisition(pts,kind)
        extra=[]
        for index in np.argsort(values)[-8:]:
            result=minimize(lambda x:-self.acquisition(np.atleast_2d(x),kind)[0],pts[index],
                method='L-BFGS-B',bounds=[(0.,1.)]*self.x.shape[1])
            if np.all(np.isfinite(result.x)): extra.append(result.x)
        pts=np.vstack([pts,extra]) if extra else pts
        return pts[np.argsort(-self.acquisition(pts,kind))]


class RecipeCodec:
    """Search two real recipe dimensions; keep DeciCo's change guard intact."""
    keys=('learning_rate','failure_weight')
    def __init__(self,reference,space):
        from modeling.recipe_space import normalize
        self.space=space;self.reference=normalize({k:reference[k] for k in space},space)
    def encode(self,recipe):
        return np.asarray([(math.log(recipe[k]/self.space[k]['min'])/math.log(self.space[k]['max']/self.space[k]['min'])
            if self.space[k]['type']=='log_float' else (recipe[k]-self.space[k]['min'])/(self.space[k]['max']-self.space[k]['min'])) for k in self.keys])
    def decode(self,x):
        from modeling.recipe_space import normalize
        if len(x)!=2 or not np.all(np.isfinite(x)) or np.any((np.asarray(x)<0)|(np.asarray(x)>1)):
            raise ValueError('Recipe coordinate out of bounds')
        r=dict(self.reference)
        for k,v in zip(self.keys,x):
            lo,hi=self.space[k]['min'],self.space[k]['max']
            r[k]=lo*(hi/lo)**float(v) if self.space[k]['type']=='log_float' else lo+(hi-lo)*float(v)
        return normalize(r,self.space)
