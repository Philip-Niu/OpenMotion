"""Verify manually scrubbed official task state, sensor and history share one phase."""
def check_reset(base,env,cmd,frame,rep):
 import torch
 from mjlab.utils.lab_api.math import quat_apply_inverse
 ids=torch.zeros(1,dtype=torch.long,device=base.device)
 base.observation_manager.reset(ids)
 base.obs_buf=base.observation_manager.compute(update_history=True,env_ids=ids)
 obs=env.get_observations();q=base.sim.data.qpos.detach().clone();v=base.sim.data.qvel.detach().clone();robot=base.scene['robot'];data=robot.data
 full_error=float((obs['full_state'][:,:36]-q).abs().max());assert full_error<1e-6
 down=torch.tensor([[0.,0.,-1.]],device=q.device)
 expected=torch.cat([quat_apply_inverse(q[:,3:7],down),v[:,3:6],q[:,7:]-data.default_joint_pos+data.encoder_bias,v[:,6:]-data.default_joint_vel,base.action_manager.action],dim=-1)
 bound=rep.proprio_noise_bounds(base.action_manager.total_action_dim,q.device)
 delta=(obs['actor']-expected).abs();excess=float((delta-bound).max());assert excess<2e-5,(excess,delta.tolist())
 cmd_ref=cmd.motion.body_state(cmd.time_steps)[0]
 reference_cache_error=float((cmd._body_pos_w-cmd_ref).abs().max());assert reference_cache_error<1e-6
 assert int(cmd.time_steps[0])==frame
 return {'reference_frame':frame,'full_state_vs_actual_qpos_max_abs':full_error,'actor_clean_expected_from_actual_qpos_qvel':True,'actor_noise_bound_max_excess':excess,'reference_body_cache_max_abs_error':reference_cache_error,'actor_sensor':obs['actor'].detach().cpu().numpy().tolist(),'expected_clean_sensor':expected.detach().cpu().numpy().tolist(),'noise_bounds':bound.detach().cpu().numpy().tolist(),'history_initialization':'Repeat the same single current sensor realization history_length times, matching official _seed_sim_history; append each new realization once','phase_after_refresh':int(cmd.time_steps[0])}
