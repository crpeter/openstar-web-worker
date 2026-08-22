import {beforeEach, describe, expect, it, vi} from 'vitest';
import {persistentNodeID, type KeyValueStore} from '../src/core/identity';
import {browserCapabilities, CoordinatorClient} from '../src/coordinator/client';
import {decodeDataset, decodeWorkUnit, resultJSON} from '../src/coordinator/protocol';
import {WorkerFailure, classifyError} from '../src/core/errors';
import {LEGACY_LOMB_SCARGLE, LOMB_SCARGLE, type ComputeBackend, type ComputeBatch, type Dataset, type PreparedDataset, type WorkResult, type WorkUnit} from '../src/core/types';
import {AdaptiveBatchController, areContiguous, childPayloads, contiguousBatches, fusedPayload} from '../src/core/batching';
import {BoundedCache} from '../src/core/cache';
import {LOCAL_MAXIMUM_RELATIVE_TOLERANCE, POWER_ABSOLUTE_TOLERANCE, POWER_RELATIVE_TOLERANCE, VALIDATOR_ID, cpuPowers, float32TotalValueSquared, frequencyGrid, gpuFrequency, lombScarglePower, powerFromSums, reduceBest, validateBest, validatorFrequency} from '../src/workloads/lombScargle/math';
import {Runtime} from '../src/worker/runtime';

beforeEach(()=>{
  vi.restoreAllMocks();
  vi.stubGlobal('navigator',{hardwareConcurrency:4,deviceMemory:8});
  vi.stubGlobal('crypto',{randomUUID:()=> '00000000-0000-4000-8000-000000000001'});
});

const raw={id:'w',projectID:'p',workloadID:LOMB_SCARGLE,datasetID:'d',payload:{frequencyStartIndex:2,startFrequency:0.1,frequencyStep:0.01,frequencyCount:3}};
const dataset:Dataset={coordinates:new Float32Array([0,0.25,0.5,0.75,1,1.25,1.5,1.75]),values:new Float32Array([0,1,0,-1,0,1,0,-1])};

describe('identity and current capabilities',()=>{
  it('persists one random UUID',async()=>{const values=new Map<string,string>();const store:KeyValueStore={get:async key=>values.get(key),set:async(key,value)=>{values.set(key,value)}};expect(await persistentNodeID(store)).toBe(await persistentNodeID(store));expect(values.size).toBe(1)});
  it('advertises both aliases with WebGPU and the local-double validator',()=>{
    const capabilities=browserCapabilities();
    expect(capabilities.computeBackends).toEqual(['webgpu']);
    expect(capabilities.workloads).toEqual([
      {workloadID:LOMB_SCARGLE,executionBackends:['webgpu'],validatorID:VALIDATOR_ID},
      {workloadID:LEGACY_LOMB_SCARGLE,executionBackends:['webgpu'],validatorID:VALIDATOR_ID},
    ]);
  });
});

describe('protocol',()=>{
  it.each([LOMB_SCARGLE,LEGACY_LOMB_SCARGLE])('routes %s through Lomb-Scargle decoding',workloadID=>expect(decodeWorkUnit({...raw,workloadID}).workloadID).toBe(workloadID));
  it('classifies invalid and unsupported work',()=>{expect(()=>decodeWorkUnit({...raw,payload:{}})).toThrow(WorkerFailure);try{decodeWorkUnit({...raw,workloadID:'other'})}catch(error){expect((error as WorkerFailure).kind).toBe('unsupported-workload')}});
  it.each([[{coordinates:[1,2,3],values:[4,5,6]}],[{times:[1,2,3],flux:[4,5,6]}]])('decodes generic and legacy datasets',value=>expect([...decodeDataset(value).coordinates]).toEqual([1,2,3]));
  it('classifies fetch failures as transport unavailable',()=>expect(classifyError(new TypeError('fetch failed'))).toBe('transport-unavailable'));
  it('serializes the generic result envelope',()=>expect(resultJSON({workUnitID:'w',nodeID:'n',status:'completed',duration:1,payload:{bestPower:2}})).toEqual({workUnitID:'w',nodeID:'n',status:'completed',duration:1,payload:{bestPower:2},errorMessage:null,failureKind:null}));
});

describe('current Apple numerical semantics',()=>{
  it('constructs every frequency with Float32 operations',()=>expect([...frequencyGrid(raw.payload)]).toEqual([Math.fround(.1),Math.fround(Math.fround(.1)+Math.fround(.01)),Math.fround(Math.fround(.1)+Math.fround(2)*Math.fround(.01))]));
  it('uses raw values and total value squared without centering, variance, or 0.5',()=>{
    const power=lombScarglePower(dataset,1);
    expect(power).toBeCloseTo(1,12);
    const shifted={...dataset,values:Float32Array.from(dataset.values,value=>value+3)};
    expect(lombScarglePower(shifted,1)).not.toBeCloseTo(power,3);
  });
  it('matches a deterministic Apple-formula fixture',()=>{
    const fixture={coordinates:new Float32Array([0.1,0.4,0.9,1.6]),values:new Float32Array([2,-1,0.5,3])};
    expect(lombScarglePower(fixture,0.375)).toBeCloseTo(0.12610035230616778,12);
  });
});

describe('local-double validator',()=>{
  const payload={frequencyStartIndex:10,startFrequency:.5,frequencyStep:.25,frequencyCount:5};
  const reference=cpuPowers(dataset,payload);
  const winner=reduceBest(reference,payload);
  it('passes the correct winning bin, checks neighbors, and uses the server validation timing contract',()=>{const validation=validateBest(dataset,payload,winner);expect(validation.validatorID).toBe(VALIDATOR_ID);expect(validation.validatedFrequencyIndices).toContain(winner.bestFrequencyIndex);expect(validation.validatedFrequencyIndices.length).toBeGreaterThan(1);expect(validation.durationSeconds).toBeGreaterThanOrEqual(0);expect(Number.isFinite(validation.durationSeconds)).toBe(true)});
  it('uses the exact current Apple tolerances',()=>{expect(POWER_ABSOLUTE_TOLERANCE).toBe(5e-5);expect(POWER_RELATIVE_TOLERANCE).toBe(.01);expect(LOCAL_MAXIMUM_RELATIVE_TOLERANCE).toBe(.01)});
  it('builds CPU frequencies by promoting Float32 inputs before Double arithmetic',()=>{const tricky={...payload,startFrequency:.1,frequencyStep:1e-7};expect(validatorFrequency(tricky,2)).toBe(Number(Math.fround(.1))+2*Number(Math.fround(1e-7)));expect(validatorFrequency(tricky,2)).not.toBe(gpuFrequency(tricky,2))});
  it('accepts power inside tolerance and rejects corruption beyond tolerance',()=>{const localIndex=winner.bestFrequencyIndex-payload.frequencyStartIndex;const expected=reference[localIndex];const allowed=Math.max(POWER_ABSOLUTE_TOLERANCE,Math.abs(expected)*POWER_RELATIVE_TOLERANCE);expect(()=>validateBest(dataset,payload,{...winner,bestPower:expected+allowed*.5})).not.toThrow();expect(()=>validateBest(dataset,payload,{...winner,bestPower:expected+allowed*2})).toThrow(/failed/)});
  it('rejects a wrong winner despite its internally correct power',()=>{const trueLocal=winner.bestFrequencyIndex-payload.frequencyStartIndex;const wrongLocal=trueLocal===0?1:trueLocal-1;const wrong={bestFrequency:frequencyGrid(payload)[wrongLocal],bestFrequencyIndex:payload.frequencyStartIndex+wrongLocal,bestPower:reference[wrongLocal]};expect(()=>validateBest(dataset,payload,wrong)).toThrow(/local maximum/)});
});

describe('Metal degenerate behavior and prepared normalization',()=>{
  it('returns zero for degenerate cosine, sine, and total-value denominators',()=>{expect(powerFromSums(1,1,0,1,1)).toBe(0);expect(powerFromSums(1,1,1,0,1)).toBe(0);expect(powerFromSums(1,1,1,1,0)).toBe(0)});
  it('returns zero rather than NaN when all coordinates collapse the sine denominator',()=>expect(lombScarglePower({coordinates:new Float32Array([0,0,0]),values:new Float32Array([1,2,3])},1)).toBe(0));
  it('rejects invalid prepared Float32 normalization',()=>{expect(()=>float32TotalValueSquared(new Float32Array([0,0,0]))).toThrow(/total value squared/);expect(()=>float32TotalValueSquared(new Float32Array([Number.POSITIVE_INFINITY]))).toThrow(/total value squared/)});
});

const nextStart=Math.fround(Math.fround(.1)+Math.fround(2)*Math.fround(.01));
const unit=(id:string,index:number,start:number,datasetID='d'):WorkUnit=>({...decodeWorkUnit(raw),id,datasetID,payload:{...raw.payload,frequencyStartIndex:index,startFrequency:start,frequencyCount:2}});

describe('fused batching and prepared cache',()=>{
  it('requires frequencyStartIndex and Float32 frequency continuity',()=>{const first=unit('a',2,.1),next=unit('b',4,nextStart);expect(areContiguous(first,next)).toBe(true);expect(areContiguous(first,{...next,payload:{...next.payload,frequencyStartIndex:5}})).toBe(false)});
  it('fuses compatible ranges into one payload but leaves noncontiguous work separate',()=>{const contiguous=[unit('a',2,.1),unit('b',4,nextStart)];expect(contiguousBatches(contiguous).map(batch=>batch.length)).toEqual([2]);expect(fusedPayload(contiguous).frequencyCount).toBe(4);expect(contiguousBatches([contiguous[0],unit('c',5,nextStart)]).map(batch=>batch.length)).toEqual([1,1])});
  it('preserves child-local Float32 grids when flattened arithmetic would differ',()=>{const step=1e-7,first=unit('a',0,.1);first.payload={...first.payload,frequencyStep:step,frequencyCount:1};const childStart=gpuFrequency(first.payload,1),second=unit('b',1,childStart);second.payload={...second.payload,frequencyStep:step,frequencyCount:2};const children=childPayloads([first,second]);const nativeChild=gpuFrequency(children[1],1),incorrectFlattened=gpuFrequency({...children[0],frequencyCount:3},2);expect(nativeChild).not.toBe(incorrectFlattened);expect(children[1].startFrequency).toBe(childStart)});
  it('destroys replaced, evicted, and cleared GPU resources',()=>{const cache=new BoundedCache<{destroy():void}>(2),a={destroy:vi.fn()},b={destroy:vi.fn()},c={destroy:vi.fn()};cache.set('a',a);cache.set('b',b);cache.get('a');cache.set('c',c);expect(b.destroy).toHaveBeenCalledOnce();cache.clear();expect(a.destroy).toHaveBeenCalledOnce();expect(c.destroy).toHaveBeenCalledOnce()});
  it('reuses one prepared upload and performs one dispatch for a contiguous batch',async()=>{
    const units=[unit('a',2,.1),unit('b',4,nextStart)];
    const prepared:PreparedDataset={dataset,destroy:vi.fn()};
    const client={register:vi.fn(),claim:vi.fn().mockResolvedValueOnce(units).mockResolvedValue([]),dataset:vi.fn().mockResolvedValue(dataset),submit:vi.fn().mockResolvedValue({accepted:true,message:'accepted'})} as unknown as CoordinatorClient;
    const backend:ComputeBackend={name:'WebGPU',prepare:vi.fn().mockResolvedValue(prepared),compute:vi.fn().mockImplementation(async(_prepared:PreparedDataset,batch:ComputeBatch)=>({powers:Float32Array.from(batch.children.flatMap(child=>[...cpuPowers(dataset,child)])),durationSeconds:.1})),destroy:vi.fn()};
    const runtime=new Runtime(client,'n',backend,snapshot=>{if(snapshot.completed===2)runtime.stop()});
    await runtime.start();
    expect(client.dataset).toHaveBeenCalledOnce();expect(backend.prepare).toHaveBeenCalledOnce();expect(backend.compute).toHaveBeenCalledOnce();expect(vi.mocked(backend.compute).mock.calls[0][1].children).toHaveLength(2);
    const submitted=vi.mocked(client.submit).mock.calls.map(call=>call[0]);
    expect(Number.isFinite((submitted[0].payload.validation as {durationSeconds:number}).durationSeconds)).toBe(true);
    expect(submitted[0].duration).toBeGreaterThan(0);expect(submitted[0].duration).toBeCloseTo(submitted[1].duration,5);
    expect(Number(submitted[0].payload.webgpuDurationSeconds)+Number(submitted[1].payload.webgpuDurationSeconds)).toBeCloseTo(.1,10);
    expect(submitted[0].payload.webgpuFusedDispatchDurationSeconds).toBe(.1);expect(submitted[1].payload.webgpuFusedDispatchDurationSeconds).toBe(.1);
  });
});

describe('browser-safe adaptive batch controller',()=>{
  it('hard-shrinks immediately above 75 ms',()=>expect(new AdaptiveBatchController(8).observe(.076)).toBe(4));
  it('shrinks after repeated soft overruns above 60 ms',()=>{const controller=new AdaptiveBatchController(8);expect(controller.observe(.065)).toBe(8);expect(controller.observe(.065)).toBe(4)});
  it('holds during cooldown after an overrun',()=>{const controller=new AdaptiveBatchController(8);controller.observe(.08);for(let sample=0;sample<4;sample++)expect(controller.observe(.01)).toBe(4)});
  it('is stable in the middle duration range',()=>{const controller=new AdaptiveBatchController(4);for(let sample=0;sample<20;sample++)expect(controller.observe(.045)).toBe(4)});
  it('grows only after sustained fast execution',()=>{const controller=new AdaptiveBatchController(2);expect(controller.observe(.01)).toBe(2);expect(controller.observe(.01)).toBe(2);expect(controller.observe(.01)).toBe(3)});
  it('never exceeds the coordinator claim cap',()=>{const controller=new AdaptiveBatchController(128,128);for(let sample=0;sample<10;sample++)controller.observe(.001);expect(controller.size).toBe(128)});
});

describe('coordinator receipts and lifecycle',()=>{
  const response=(status:number,body:unknown)=>({status,ok:status>=200&&status<300,json:vi.fn().mockResolvedValue(body)}) as unknown as Response;
  it.each([{accepted:true,message:'accepted'},{accepted:true,message:'identical result already accepted'}])('accepts a positive receipt: $message',async receipt=>{vi.stubGlobal('fetch',vi.fn().mockResolvedValue(response(200,receipt)));await expect(new CoordinatorClient().submit({workUnitID:'w',nodeID:'n',status:'completed',duration:1,payload:{}})).resolves.toEqual(receipt)});
  it('rejects HTTP 409 instead of treating it as completed',async()=>{vi.stubGlobal('fetch',vi.fn().mockResolvedValue(response(409,{accepted:false,message:'different result already accepted'})));await expect(new CoordinatorClient().submit({workUnitID:'w',nodeID:'n',status:'completed',duration:1,payload:{}})).rejects.toThrow('different result')});
  it('does not increment completed when a result receipt is rejected',async()=>{
    const one={...decodeWorkUnit(raw),payload:{...raw.payload,startFrequency:1,frequencyCount:1}};
    const prepared:PreparedDataset={dataset,destroy:vi.fn()};
    const client={register:vi.fn(),claim:vi.fn().mockResolvedValueOnce([one]).mockResolvedValue([]),dataset:vi.fn().mockResolvedValue(dataset),submit:vi.fn().mockRejectedValue(new WorkerFailure('workload-validation','rejected'))} as unknown as CoordinatorClient;
    const backend:ComputeBackend={name:'WebGPU',prepare:vi.fn().mockResolvedValue(prepared),compute:vi.fn().mockResolvedValue({powers:new Float32Array([1]),durationSeconds:.1}),destroy:vi.fn()};
    const runtime=new Runtime(client,'n',backend,snapshot=>{if(snapshot.failed===1)runtime.stop()});await runtime.start();expect(runtime.current.completed).toBe(0);
  });
  it('excludes delayed failed-result submission from a successful sibling duration',async()=>{
    let clock=0;vi.spyOn(performance,'now').mockImplementation(()=>clock);
    const units=[unit('bad',2,.1),unit('good',4,nextStart)],prepared:PreparedDataset={dataset,destroy:vi.fn()};
    const submitted:WorkResult[]=[];
    const client={register:vi.fn(),claim:vi.fn().mockResolvedValueOnce(units).mockResolvedValue([]),dataset:vi.fn().mockResolvedValue(dataset),submit:vi.fn().mockImplementation(async(result:WorkResult)=>{submitted.push(result);if(result.status==='failed')clock+=100_000;return{accepted:true,message:'accepted'}})} as unknown as CoordinatorClient;
    const goodPowers=cpuPowers(dataset,units[1].payload);
    const backend:ComputeBackend={name:'WebGPU',prepare:vi.fn().mockResolvedValue(prepared),compute:vi.fn().mockImplementation(async()=>{clock=40;return{powers:new Float32Array([999,0,...goodPowers]),durationSeconds:.02}}),destroy:vi.fn()};
    const runtime=new Runtime(client,'n',backend,snapshot=>{if(snapshot.completed===1)runtime.stop()});await runtime.start();
    const success=submitted.find(result=>result.status==='completed')!;
    expect(success.duration).toBeCloseTo(.02,10);
  });
  it('stop is idempotent and destroys the backend only once',()=>{const backend:ComputeBackend={name:'fake',prepare:vi.fn(),compute:vi.fn(),destroy:vi.fn()};const runtime=new Runtime({} as CoordinatorClient,'n',backend);runtime.stop();runtime.stop();expect(runtime.current.state).toBe('STOPPED');expect(backend.destroy).toHaveBeenCalledOnce()});
  it('stop cancels no-work backoff and releases the backend',async()=>{const client={register:vi.fn(),claim:vi.fn().mockResolvedValue([])} as unknown as CoordinatorClient;const backend:ComputeBackend={name:'fake',prepare:vi.fn(),compute:vi.fn(),destroy:vi.fn()};const runtime=new Runtime(client,'n',backend);const running=runtime.start();await vi.waitFor(()=>expect(client.claim).toHaveBeenCalled());runtime.stop();await running;expect(runtime.current.state).toBe('STOPPED');expect(backend.destroy).toHaveBeenCalledOnce()});
  it('device loss cancels work and enters ERROR',()=>{const backend:ComputeBackend={name:'fake',prepare:vi.fn(),compute:vi.fn(),destroy:vi.fn()};const runtime=new Runtime({} as CoordinatorClient,'n',backend);runtime.deviceLost();expect(runtime.current.state).toBe('ERROR')});
});
