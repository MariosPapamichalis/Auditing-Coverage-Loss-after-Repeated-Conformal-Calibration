"""Projected optimizer for the priced worst-case upper bound. Derived from the frozen panel fitter."""
import numpy as np
from panel import FeatureGame
from audit import N_X, N_Y, FIT_TARGET, TEMP, STEPS

class PricedGame(FeatureGame):
    def priced_fit(self,ids,ranks,pars,mode,scale,price):
        weight,cost=self.risk[ids],self.cost[ids]
        loss=np.ascontiguousarray((weight-weight[:,:1]-price)/scale)
        good=np.ascontiguousarray(cost<=cost[:,:1],dtype=np.uint8)
        key,x,y=self.coordinates(ids,ranks,pars,mode)
        length=self.J*N_X*N_Y
        mass=np.zeros(length)
        for off,w in [(0,(1-x)*(1-y)),(1,(1-x)*y),(N_Y,x*(1-y)),(N_Y+1,x*y)]:
            mass+=np.bincount((key+off).ravel(),w.ravel(),minlength=length)/key.size
        metric=np.maximum(mass,1e-7)
        slope=mass/metric
        def project(v):
            trial=np.clip(v,0,1)
            if mass@trial <= FIT_TARGET:
                return trial
            lo,hi=0,max(1.,np.max(np.maximum(v[mass>0],0)/slope[mass>0]))
            for _ in range(35):
                mid=(lo+hi)/2
                if mass@np.clip(v-mid*slope,0,1)>FIT_TARGET: lo=mid
                else: hi=mid
            return np.clip(v-hi*slope,0,1)
        def obj(v):
            grad=np.zeros(length)
            value=self.lib.soft_loss(len(key),key.shape[1],N_Y,key,x,y,loss,good,v,TEMP,grad)
            return value,grad
        current=np.zeros(length); ypoint=current.copy(); momentum=1.; step=.05
        for it in range(STEPS):
            value,g=obj(ypoint)
            for attempt in range(25):
                nxt=project(ypoint-step*g/metric)
                delta=nxt-ypoint
                if obj(nxt)[0] <= value+g@delta+(metric@(delta**2))/(2*step)+1e-12: break
                step *= .5
            newmoment=(1+np.sqrt(1+4*momentum**2))/2
            ypoint=nxt+(momentum-1)/newmoment*(nxt-current)
            current=nxt; momentum=newmoment; step=min(1.,step*1.12)
        return current
