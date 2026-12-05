"""High-precision recovery of the unchanged bounded weighted projection.

Successful original calls return verbatim. Only the original solver's explicit
summation-residual ArithmeticError may use Decimal; bounds, weights, objective
and tolerance remain unchanged. No fitting, data access or response selection.
"""
from contextlib import AbstractContextManager
from decimal import Decimal,localcontext
import math
import numpy as np

def decimal_projection(z,scales,total,lower=0.,upper=1.,tol=1e-10):
    z=np.asarray(z,dtype=float);scales=np.asarray(scales,dtype=float)
    lo=np.broadcast_to(np.asarray(lower,float),z.shape);hi=np.broadcast_to(np.asarray(upper,float),z.shape)
    if z.ndim!=1 or scales.shape!=z.shape or not np.isfinite(z).all() or not np.isfinite(scales).all() or np.any(scales<=0) or np.any(lo>hi) or not np.isfinite(lo).all() or not np.isfinite(hi).all() or not math.isfinite(total) or not math.isfinite(tol) or tol<=0:
        raise ValueError('Finite bounded one-dimensional weighted simplex required')
    if total<float(lo.sum())-tol or total>float(hi.sum())+tol:raise ValueError('Infeasible original residual total')
    if not len(z):
        if abs(total)<=tol:return z.copy(),{'empty':True}
        raise ValueError('Nonzero residual with no free cells')
    weights=np.maximum((scales/max(float(scales.max()),1e-300))**2,1e-24)
    # Decimal.from_float preserves exactly the float64 problem actually solved
    # by the original routine, including its normalized/floored weight vector.
    D=lambda v:Decimal.from_float(float(v))
    with localcontext() as ctx:
        ctx.prec=100
        zd,wd,ld,hd=map(lambda a:list(map(D,a)),[z,weights,lo,hi]);target=D(total)
        if target<sum(ld) or target>sum(hd):raise ValueError('Exact float64 bounds exclude target')
        left=min((a-b)/w for a,b,w in zip(zd,hd,wd));right=max((a-b)/w for a,b,w in zip(zd,ld,wd))
        for _ in range(512):
            mid=(left+right)/2
            xd=[min(max(a-mid*w,l),h) for a,w,l,h in zip(zd,wd,ld,hd)]
            if sum(xd)>target:left=mid
            else:right=mid
        lagrange=(left+right)/2
        xd=[min(max(a-lagrange*w,l),h) for a,w,l,h in zip(zd,wd,ld,hd)]
        x=np.asarray(list(map(float,xd)),float)
        exact_residual=target-sum(xd)
        certificate={'precision_decimal_digits':100,'bisection_steps':512,'lambda_left':str(left),'lambda_right':str(right),'exact_decimal_residual':str(exact_residual),'float64_weights_unchanged':True}
    residual=float(total-math.fsum(x))
    if abs(residual)>tol:raise ArithmeticError('High-precision float readback exceeds original tolerance')
    if residual:
        slack=hi-x if residual>0 else x-lo;k=int(np.argmax(slack))
        if slack[k]>=abs(residual):x[k]+=residual
    if np.any(x<lo) or np.any(x>hi) or max(abs(float(total-x.sum())),abs(float(total-math.fsum(x))))>tol:
        raise ArithmeticError('High-precision projection fails unchanged bounds or tolerance')
    certificate['float64_sum_residual']=float(total-x.sum())
    return x,certificate

class NativeResidualRecovery(AbstractContextManager):
    """Narrow, non-nestable process-local context with unconditional restoration."""
    def __init__(self,module):self.module=module;self.events=[];self.original=None;self.wrapper=None
    def __enter__(self):
        if self.original is not None or getattr(self.module.bounded_weighted_simplex,'_numerical_recovery_wrapper',False):raise RuntimeError('Nested numerical recovery refused')
        self.original=self.module.bounded_weighted_simplex
        original=self.original
        def wrapper(z,scales,total,lower=0.,upper=1.,tol=self.module.TOL):
            try:return original(z,scales,total,lower,upper,tol)
            except ArithmeticError as error:
                if not str(error).startswith('weighted projection residual '):raise
                x,proof=decimal_projection(z,scales,total,lower,upper,tol)
                self.events.append({'original_error':str(error),'z':np.asarray(z).tolist(),'scales':np.asarray(scales).tolist(),'total':float(total),'lower':np.broadcast_to(lower,np.shape(z)).tolist(),'upper':np.broadcast_to(upper,np.shape(z)).tolist(),'tol':float(tol),'solution':x.tolist(),'certificate':proof})
                return x
        wrapper._numerical_recovery_wrapper=True
        self.wrapper=wrapper;self.module.bounded_weighted_simplex=wrapper
        return self
    def __exit__(self,typ,value,tb):
        changed=self.module.bounded_weighted_simplex is not self.wrapper
        self.module.bounded_weighted_simplex=self.original
        if changed:raise RuntimeError('Numerical recovery hook changed inside its context')
        return False
