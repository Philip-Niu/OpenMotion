"""Explicit development revision of the DCM-inspired template executor.

Select make_walker("dcm", execution_version="physical_v2"). The historical
implementation remains the default. This revision is the same template family,
not a new algorithm, a reproduced Englsberger controller, or a qualified walker.
"""
from __future__ import annotations
import numpy as np
from openmotion.control.walkers.base import Walker
from openmotion.control.walkers.gait import GaitPlan, LegIK
from openmotion.control.walkers import DCMWalker
from openmotion.robots.profile import foot_contact_point


def sole_center(model, data, body, tolerance):
    """A fixed reference point at the center of the lowest collision support.

    Unlike selecting one lowest mesh vertex, this definition is stable under
    tiny reset perturbations that exchange which toe/heel corner is lowest.
    It is fixed in the foot body after reset, not recomputed during swing.
    """
    import mujoco
    clouds=[]
    for g in range(model.ngeom):
        if model.geom_bodyid[g]!=body or not (model.geom_contype[g] or model.geom_conaffinity[g]):continue
        kind=int(model.geom_type[g]);size=model.geom_size[g]
        if kind==int(mujoco.mjtGeom.mjGEOM_MESH):
            mid=int(model.geom_dataid[g]);a=int(model.mesh_vertadr[mid]);n=int(model.mesh_vertnum[mid]);pts=model.mesh_vert[a:a+n].copy()
        elif kind==int(mujoco.mjtGeom.mjGEOM_BOX):
            pts=np.array([[x,y,z] for x in [-size[0],size[0]] for y in [-size[1],size[1]] for z in [-size[2],size[2]]])
        else:
            radius=float(size[0]);height=float(size[1]) if kind in [int(mujoco.mjtGeom.mjGEOM_CAPSULE),int(mujoco.mjtGeom.mjGEOM_CYLINDER)] else 0.
            pts=np.array([[x*radius,y*radius,z*radius+h] for h in [-height,height] for x,y,z in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]])
        clouds.append(pts@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g])
    if not clouds:return foot_contact_point(model,data,body)
    pts=np.vstack(clouds);bottom=float(pts[:,2].min());support=pts[pts[:,2]<=bottom+tolerance]
    return np.r_[(support[:,:2].min(axis=0)+support[:,:2].max(axis=0))/2,bottom]


def true_com(model, data):
    return np.sum(model.body_mass[:, None] * data.xipos, axis=0) / model.body_mass.sum()


class PhysicalAnkleStrategy:
    """Signed feedback using inertial CoM and compiled pitch axes only.

    Optional development component. Yaw joints never receive sagittal feedback.
    Gains map meters to radians, and a small explicit angle bound is applied.
    The physical_v2 executor primarily regulates CoM through its pose reference.
    """
    def __init__(self, kp_ankle=.8, kp_hip=.4, kd=.15, enable_hip=True, sign=1.):
        self.kp_ankle=kp_ankle; self.kp_hip=kp_hip; self.kd=kd
        self.enable_hip=enable_hip; self.sign=sign
    def correction(self, env, profile):
        m,d=env.model,env.data
        feet=env.foot_positions(); center=feet.mean(axis=0)
        err=true_com(m,d)[:2]-center[:2]; vel=env.base_velocity()[:2]
        w=np.sqrt(9.81/max(float(true_com(m,d)[2]-center[2]),.05))
        demand=err[0]+vel[0]/w
        body_y=d.xmat[profile.trunk_body].reshape(3,3)[:,1]
        out={}
        for leg in profile.leg_joints:
            for j in leg:
                name=profile.joint_names[j].lower()
                axis=float(np.dot(d.xaxis[j],body_y))
                if abs(axis)<.8 or 'yaw' in name or 'roll' in name:
                    continue
                if 'ankle' in name or 'foot' in name:
                    value=self.sign*np.sign(axis)*(self.kp_ankle*demand+self.kd*vel[0])
                elif self.enable_hip and ('hip' in name or 'thigh' in name):
                    value=-self.sign*np.sign(axis)*self.kp_hip*demand
                else:
                    continue
                out[j]=float(np.clip(value,-.10,.10))
        return out


class BalanceOnlyDCMWalker(DCMWalker):
    """Ablation: historical gait/IK with only signed inertial-CoM balance changed."""
    execution_version='balance_v2'
    def __init__(self, profile, **kw):
        super().__init__(profile, **kw)
        self.balance=PhysicalAnkleStrategy(**{k:v for k,v in kw.items() if k in
            ('kp_ankle','kp_hip','kd','enable_hip')},sign=float(kw.get('balance_sign',1.)))


class SolePoseIK(LegIK):
    """Body-fixed sole point, pose tracking, and a per-control-step joint bound."""
    def __init__(self, env, leg, *, max_joint_speed=3., orientation_weight=.12,
                 posture_weight=.01, continuity=True, point_mode='sole'):
        super().__init__(env.profile,leg,iters=35)
        self.local_point=np.zeros(3)
        if point_mode=='sole':
            R=env.data.xmat[self.foot_body].reshape(3,3)
            self.local_point=R.T@(sole_center(env.model,env.data,self.foot_body,max(.005*env.profile.stand_hip_height,.002))
                                      -env.data.xpos[self.foot_body])
        self.nominal=env.data.qpos[self.qadr].copy()
        self.previous=self.nominal.copy()
        # An explicit G1 posture prior selects the flexed-knee branch near a
        # straight-leg singularity; actual commands still obey continuity.
        names=[self.profile.joint_names[j] for j in self.joints]
        for side in ('left','right'):
            declared={f'{side}_hip_pitch_joint':-.15,
                      f'{side}_knee_joint':.30,
                      f'{side}_ankle_pitch_joint':-.15}
            if set(declared).issubset(names):
                for name,value in declared.items():
                    k=names.index(name)
                    self.nominal[k]=np.clip(value,self.lo[k],self.hi[k])
        self.R_ref=env.data.xmat[self.foot_body].reshape(3,3).copy()
        self.rate=float(max_joint_speed);self.orientation_weight=float(orientation_weight)
        self.posture_weight=float(posture_weight);self.continuity=bool(continuity)
        self.last_info={}
    def point(self, data):
        return data.xpos[self.foot_body]+data.xmat[self.foot_body].reshape(3,3)@self.local_point
    def solve_pose(self, target, base_qpos, dt):
        import mujoco
        q=self.previous.copy(); prev=q.copy(); target=np.asarray(target)
        lo=self.lo.copy();hi=self.hi.copy()
        if self.continuity:
            lo=np.maximum(lo,prev-self.rate*dt);hi=np.minimum(hi,prev+self.rate*dt)
        q=np.clip(q,lo,hi)
        scale=max(self.profile.stand_hip_height,.05)
        wr=self.orientation_weight*scale; wp=self.posture_weight*scale
        wt=.02*scale if self.continuity else 0.
        def evaluate(qq,jacobian=False):
            self.data.qpos[:]=base_qpos;self.data.qpos[self.qadr]=qq
            for c in self.couplings:c.synchronize(self.model,self.data.qpos)
            mujoco.mj_forward(self.model,self.data)
            point=self.point(self.data);R=self.data.xmat[self.foot_body].reshape(3,3)
            er=.5*sum((np.cross(R[:,i],self.R_ref[:,i]) for i in range(3)))
            ep=target-point
            cost=float(ep@ep+wr*wr*(er@er)+wp*wp*np.sum((qq-self.nominal)**2)
                       +wt*wt*np.sum((qq-prev)**2))
            if not jacobian:return cost,ep,er
            Jp=np.zeros((3,self.model.nv));Jr=np.zeros_like(Jp)
            mujoco.mj_jac(self.model,self.data,Jp,Jr,point,self.foot_body)
            jp=Jp[:,self.dadr].copy();jr=Jr[:,self.dadr].copy()
            for c in self.couplings:
                col=self.joints.index(c.driven_joint);a=self.model.jnt_dofadr[c.drive_joint]
                jp[:,col]+=Jp[:,a]/c.slope;jr[:,col]+=Jr[:,a]/c.slope
            A=np.vstack([jp,wr*jr,wp*np.eye(len(q)),wt*np.eye(len(q))])
            b=np.r_[ep,wr*er,wp*(self.nominal-qq),wt*(prev-qq)]
            return cost,ep,er,A,b
        for _ in range(self.iters):
            cost,ep,er,A,b=evaluate(q,True)
            dq=np.linalg.solve(A.T@A+1e-8*np.eye(len(q)),A.T@b)
            if np.linalg.norm(dq)<1e-7:break
            improved=False
            for alpha in [1.,.5,.25,.125,.0625]:
                candidate=np.clip(q+alpha*dq,lo,hi)
                if evaluate(candidate)[0]<cost:
                    q=candidate;improved=True;break
            if not improved:break
        _,ep,er=evaluate(q)
        self.previous=q.copy()
        self.last_info={'position_error_m':float(np.linalg.norm(ep)),
                        'orientation_error_sine':float(np.linalg.norm(er)),
                        'joint_step_max_rad':float(np.max(np.abs(q-prev)))}
        return q


class PhysicalDCMWalker(Walker):
    """Slow flat-ground component experiment with continuous commanded progress.

    Contact-frame IK, warm-started pose regularization and a bounded virtual-CoM
    pose reference replace the historical unconstrained origin-point executor.
    This is deliberately a development gait with a declared slow command range.
    """
    key='dcm';execution_version='physical_v2'
    def __init__(self,profile,**kw):
        super().__init__(profile,**kw)
        self.plan=GaitPlan(period=float(kw.get('period',2.)),duty=float(kw.get('duty',.8)),
                           forward_speed=float(kw.get('forward_speed',0.)))
        if not .5<self.plan.duty<1.:raise ValueError('physical_v2 requires double support')
        self.height=max(profile.stand_hip_height,.05)
        self.warmup=float(kw.get('warmup',.6));self.height_drop=float(kw.get('height_drop_rel',.025))*self.height
        self.lift=float(kw.get('step_height',.04*self.height))
        self.speed_limit=float(kw.get('max_step_rel',.35))*self.height/self.plan.period
        self.k_body=float(kw.get('k_body',.8))
        self.balance_enabled=bool(kw.get('balance_enabled',False))
        self.balance=PhysicalAnkleStrategy(kp_ankle=.3,kp_hip=.1,kd=.05,enable_hip=True)
    def reset(self,env):
        import mujoco
        super().reset(env)
        if len(self.profile.feet)!=2:raise ValueError('physical_v2 pilot is declared for bipeds only')
        self.ik=[SolePoseIK(env,i,max_joint_speed=float(self.cfg.get('max_joint_speed',3.)),
                           orientation_weight=float(self.cfg.get('orientation_weight',.12)),
                           posture_weight=float(self.cfg.get('posture_weight',.01)),
                           continuity=bool(self.cfg.get('continuity',True)),
                           point_mode=self.cfg.get('point_mode','sole')) for i in range(2)]
        self._q_leg=[ik.previous.copy() for ik in self.ik]
        self._feet=np.array([ik.point(env.data) for ik in self.ik]);self._planted=self._feet.copy()
        self._lift=self._feet.copy();self._land=self._feet.copy();self._tgt_filt=self._feet.copy()
        self._nominal_z=self._feet[:,2].copy();self._prev_stance=[True,True]
        self.plan.phases=[0.,.5]
        # Phase0 transfers toward the positive-y foot before the other lifts.
        if self._feet[0,1]<self._feet[1,1]:self.plan.phases=[.5,0.]
        self.left=int(np.argmax(self._feet[:,1]));self.right=1-self.left
        self.phase_time=0.;self.velocity=0.;self.walking=False;self.has_walked=False
        self._com0=true_com(env.model,env.data).copy();self._com_x=float(self._com0[0])
        self._body_z=float(env.data.xpos[self.profile.trunk_body,2]);self._root_quat=None
        free=next(j for j in range(env.model.njnt) if env.model.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE)
        self._free_adr=int(env.model.jnt_qposadr[free]);self._root_quat=env.data.qpos[self._free_adr+3:self._free_adr+7].copy()
        self.last_diagnostics={}
    @staticmethod
    def smooth(x):
        x=float(np.clip(x,0,1));return x*x*(3-2*x)
    def act(self,env):
        m,d=env.model,env.data;dt=self.step_dt(env);t=self.t
        command=float(self.plan.forward_speed)
        if abs(command)>self.speed_limit+1e-9:
            raise ValueError(f'physical_v2 slow command range is +/-{self.speed_limit:.4f} m/s')
        self.last_consumed_command=np.array([command,0.,0.])
        if not self.has_walked and abs(command)<1e-7:
            # Zero command never starts a gait or modifies a valid home hold.
            self.last_diagnostics={'phase_time':0.,'stance':[True,True],
                'com_actual':true_com(m,d).tolist(),'planned_velocity':0.,
                'zero_home_hold':True,'ik':[]}
            self.t+=dt
            return self._q0.copy()
        if t<self.warmup:
            self.velocity=0.;stance=[True,True]
        else:
            self.velocity+=float(np.clip(command-self.velocity,-.15*dt,.15*dt))
            if abs(command)>1e-7 and not self.walking:
                self.walking=True;self.has_walked=True;self.phase_time=0.
            stance=[self.plan.in_stance(i,self.phase_time) for i in range(2)] if self.walking else [True,True]
            if self.walking and abs(self.velocity)<1e-7 and all(stance):
                self.walking=False;stance=[True,True]
        self._com_x+=self.velocity*dt
        warm=self.smooth(t/max(self.warmup,1e-6))
        x_ref=(1-warm)*self._com0[0]+warm*self._feet[:,0].mean()+(self._com_x-self._com0[0])
        center_y=float(self._planted[:,1].mean());y_ref=center_y
        if self.walking:
            phase=(self.phase_time/self.plan.period)%1.;shift=self.plan.duty-.5
            if phase<shift:
                a=self.smooth(phase/shift);start=center_y if self.phase_time<self.plan.period/2 else self._planted[self.right,1]
                y_ref=(1-a)*start+a*self._planted[self.left,1]
            elif phase<.5:y_ref=self._planted[self.left,1]
            elif phase<self.plan.duty:
                a=self.smooth((phase-.5)/shift);y_ref=(1-a)*self._planted[self.left,1]+a*self._planted[self.right,1]
            else:y_ref=self._planted[self.right,1]
        # Keep a geometric inward margin instead of driving CoM to the full
        # lateral foot-center excursion and exhausting ankle-roll range.
        y_ref=center_y+float(self.cfg.get('support_fraction',.85))*(y_ref-center_y)
        now=np.array([ik.point(d) for ik in self.ik])
        for i in range(2):
            if self._prev_stance[i] and not stance[i]:
                self._lift[i]=now[i]
                remaining=(1.-self.plan.phase_of(i,self.phase_time))*self.plan.period
                self._land[i]=self._planted[i].copy()
                self._land[i,0]=x_ref+self.velocity*(remaining+.5*self.plan.period*self.plan.duty)
                self._land[i,2]=self._nominal_z[i]
            if not self._prev_stance[i] and stance[i]:self._planted[i]=self._land[i].copy()
            if stance[i]:self._tgt_filt[i]=self._planted[i].copy()
            else:
                u=self.plan.swing_progress(i,self.phase_time);a=self.smooth(u)
                self._tgt_filt[i]=(1-a)*self._lift[i]+a*self._land[i]
                self._tgt_filt[i,2]+=self.lift*np.sin(np.pi*u)
        com=true_com(m,d);body=d.xpos[self.profile.trunk_body]
        desired=np.array([x_ref,y_ref,self._body_z-self.height_drop*warm])
        desired[:2]-=(com-body)[:2]
        # Use measured DCM error, not only planned CoM position: velocity must
        # decay before the transfer reaches the edge of a support foot.
        import mujoco
        jac_com=np.zeros((3,m.nv))
        free_body=int(m.jnt_bodyid[next(j for j in range(m.njnt) if m.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE)])
        mujoco.mj_jacSubtreeCom(m,d,jac_com,free_body)
        com_velocity=jac_com@d.qvel
        omega=np.sqrt(9.81/max(float(com[2]-self._planted[:,2].mean()),.05))
        desired[:2]-=float(self.cfg.get('velocity_gain',1.))*(com_velocity[:2]-np.array([self.velocity,0.]))/omega
        delta=self.k_body*(desired-body);delta=np.clip(delta,-.06*self.height,.06*self.height)
        virtual=d.qpos.copy();virtual[self._free_adr:self._free_adr+3]+=delta
        # A reflected virtual root attitude supplies restoring posture feedback;
        # merely assuming an upright root removed the measured attitude error.
        import mujoco
        qa=d.qpos[self._free_adr+3:self._free_adr+7].copy()
        inverse_ref=self._root_quat*np.array([1.,-1.,-1.,-1.])
        error=np.empty(4);mujoco.mju_mulQuat(error,qa,inverse_ref)
        if error[0]<0:error=-error
        vec=error[1:];norm=float(np.linalg.norm(vec));gain=float(self.cfg.get('attitude_gain',.5))
        correction=np.array([1.,0.,0.,0.])
        if norm>1e-10:
            angle=2*np.arctan2(norm,error[0]);half=-gain*angle/2
            correction=np.r_[np.cos(half),vec/norm*np.sin(half)]
        target_quat=np.empty(4);mujoco.mju_mulQuat(target_quat,correction,self._root_quat)
        virtual[self._free_adr+3:self._free_adr+7]=target_quat
        q=self._q0.copy()
        for i,ik in enumerate(self.ik):
            qj=ik.solve_pose(self._tgt_filt[i],virtual,dt);self._q_leg[i]=qj
            for a,value in ik.actuator_targets(qj).items():q[a]=value
        if self.balance_enabled:q=self._apply_balance(env,q)
        self._prev_stance=list(stance)
        self.last_diagnostics={'phase_time':self.phase_time,'stance':stance,'com_reference':[float(x_ref),float(y_ref)],
                               'com_actual':com.tolist(),'com_velocity':com_velocity.tolist(),'planned_velocity':self.velocity,
                               'ik':[ik.last_info.copy() for ik in self.ik]}
        if self.walking:self.phase_time+=dt
        self.t+=dt
        return q
