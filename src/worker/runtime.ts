import {CoordinatorClient, browserCapabilities} from '../coordinator/client';
import {BoundedCache} from '../core/cache';
import {AdaptiveBatchController, childPayloads, contiguousBatches, fusedPayload} from '../core/batching';
import {classifyError} from '../core/errors';
import type {ComputeBackend, LifecycleState, PreparedDataset, WorkResult, WorkUnit} from '../core/types';
import {reduceBest, validateBest} from '../workloads/lombScargle/math';

export interface Snapshot {
  state:LifecycleState; completed:number; failed:number; batchSize:number;
  throughput:number; computeSeconds:number; currentWorkload:string; coordinatorState:string;
}

export class Runtime {
  private abort?:AbortController;
  private readonly cache=new BoundedCache<PreparedDataset>(3);
  private readonly batchController=new AdaptiveBatchController(1,128);
  private snapshot:Snapshot={state:'IDLE',completed:0,failed:0,batchSize:1,throughput:0,computeSeconds:0,currentWorkload:'None',coordinatorState:'Unknown'};

  constructor(
    private readonly client:CoordinatorClient,
    private readonly nodeID:string,
    private readonly backend:ComputeBackend,
    private readonly update:(snapshot:Snapshot)=>void=()=>undefined,
  ) {}

  get current():Snapshot { return this.snapshot; }

  stop():void {
    if(this.snapshot.state==='STOPPED')return;
    this.abort?.abort();
    this.cache.clear();
    this.backend.destroy();
    this.set({state:'STOPPED',currentWorkload:'None'});
  }

  deviceLost():void {
    this.abort?.abort();
    this.cache.clear();
    this.set({state:'ERROR',coordinatorState:'GPU device lost'});
  }

  async start():Promise<void> {
    if(this.abort)return;
    this.abort=new AbortController();
    const signal=this.abort.signal;
    try {
      this.set({state:'REGISTERING'});
      await this.client.register(this.nodeID,browserCapabilities(this.backend.name));
      this.set({state:'READY',coordinatorState:'Connected'});
      let failures=0;
      while(!signal.aborted) {
        this.set({state:'CLAIMING'});
        let units:WorkUnit[];
        try { units=await this.client.claim(this.nodeID,this.snapshot.batchSize); failures=0; }
        catch { failures++; this.set({state:'BACKOFF',coordinatorState:'Network unavailable'}); await this.sleep(this.backoff(failures),signal); continue; }
        if(!units.length) { this.set({state:'BACKOFF',currentWorkload:'None'}); await this.sleep(2000+Math.random()*1000,signal); continue; }
        for(const batch of contiguousBatches(units)) {
          if(signal.aborted)break;
          await this.executeBatch(batch,signal);
        }
      }
    } catch(error) {
      if(!signal.aborted)this.set({state:'ERROR',coordinatorState:error instanceof Error?error.message:'Unknown error'});
    } finally {
      this.abort=undefined;
      if(signal.aborted && this.snapshot.state!=='ERROR' && this.snapshot.state!=='STOPPED')this.set({state:'STOPPED'});
    }
  }

  private async executeBatch(batch:WorkUnit[],signal:AbortSignal):Promise<void> {
    const groupStarted=performance.now();
    const first=batch[0], key=`${first.projectID}:${first.datasetID}`;
    this.set({currentWorkload:first.workloadID});
    let prepared:PreparedDataset|undefined;
    try {
      prepared=this.cache.get(key);
      if(!prepared) {
        this.set({state:'FETCHING_DATASET'});
        const decoded=await this.client.dataset(first.projectID,first.datasetID);
        prepared=await this.backend.prepare(decoded);
        this.cache.set(key,prepared);
      }
      if(signal.aborted)return;
      const payload=fusedPayload(batch);
      this.set({state:'COMPUTING'});
      const gpu=await this.backend.compute(prepared,{children:childPayloads(batch)},signal);
      let offset=0;
      const outcomes:Array<{unit:WorkUnit;result:WorkResult}>=[];
      for(const unit of batch) {
        const powers=gpu.powers.subarray(offset,offset+unit.payload.frequencyCount);
        offset+=unit.payload.frequencyCount;
        try {
          this.set({state:'VALIDATING'});
          const best=reduceBest(powers,unit.payload);
          const validation=validateBest(prepared.dataset,unit.payload,best);
          const evaluations=prepared.dataset.coordinates.length*unit.payload.frequencyCount;
          outcomes.push({unit,result:{
            workUnitID:unit.id,nodeID:this.nodeID,status:'completed',duration:0,
            payload:{...best,bestPeriodDays:1/best.bestFrequency,validatorID:validation.validatorID,validation,
              webgpuDurationSeconds:0,webgpuFusedDispatchDurationSeconds:gpu.durationSeconds,
              frequenciesEvaluated:unit.payload.frequencyCount,sampleCount:prepared.dataset.coordinates.length,
              sampleFrequencyEvaluations:evaluations},
          }});
        } catch(error) {
          outcomes.push({unit,result:this.failureResult(unit,error,0)});
          this.set({failed:this.snapshot.failed+1});
        }
      }
      const groupDuration=(performance.now()-groupStarted)/1000;
      for(const {unit,result} of outcomes) {
        const share=unit.payload.frequencyCount/payload.frequencyCount;
        result.duration=groupDuration*share;
        if(result.status==='completed')result.payload.webgpuDurationSeconds=gpu.durationSeconds*share;
      }
      for(const {result} of outcomes) {
        if(signal.aborted)break;
        try {
          this.set({state:'SUBMITTING'});
          const receipt=await this.client.submit(result);
          if(receipt.accepted&&result.status==='completed')this.set({completed:this.snapshot.completed+1,coordinatorState:receipt.message});
        } catch(error) {
          if(result.status==='completed')this.set({failed:this.snapshot.failed+1});
          this.set({coordinatorState:error instanceof Error?error.message:'Result rejected'});
        }
      }
      const evaluations=prepared.dataset.coordinates.length*payload.frequencyCount;
      const throughput=gpu.durationSeconds?evaluations/gpu.durationSeconds:0;
      this.set({
        computeSeconds:this.snapshot.computeSeconds+gpu.durationSeconds,
        throughput,
        batchSize:this.batchController.observe(gpu.durationSeconds),
      });
    } catch(error) {
      if(signal.aborted)return;
      const elapsed=(performance.now()-groupStarted)/1000;
      const frequencies=batch.reduce((sum,unit)=>sum+unit.payload.frequencyCount,0);
      for(const unit of batch) {
        this.set({failed:this.snapshot.failed+1});
        const result=this.failureResult(unit,error,elapsed*unit.payload.frequencyCount/frequencies);
        if(signal.aborted)break;
        try{this.set({state:'SUBMITTING'});await this.client.submit(result)}catch{/* coordinator expiry recovers an unreported claim */}
      }
    }
  }

  private failureResult(unit:WorkUnit,error:unknown,duration:number):WorkResult {
    return {workUnitID:unit.id,nodeID:this.nodeID,status:'failed',duration,payload:{},errorMessage:error instanceof Error?error.message:String(error),failureKind:classifyError(error)};
  }

  private set(patch:Partial<Snapshot>):void { this.snapshot={...this.snapshot,...patch}; this.update(this.snapshot); }
  private backoff(failures:number):number { return Math.min(30000,500*2**Math.min(failures,6))*(.75+Math.random()*.5); }
  private sleep(ms:number,signal:AbortSignal):Promise<void> { return new Promise(resolve=>{const id=setTimeout(done,ms);function done(){signal.removeEventListener('abort',stop);resolve()}function stop(){clearTimeout(id);done()}signal.addEventListener('abort',stop,{once:true})}); }
}
