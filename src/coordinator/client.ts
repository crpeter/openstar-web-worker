import type {WorkResult, WorkUnit} from '../core/types';
import {LEGACY_LOMB_SCARGLE, LOMB_SCARGLE} from '../core/types';
import {decodeDataset, decodeWorkUnit, resultJSON} from './protocol';
import {WorkerFailure} from '../core/errors';
import {VALIDATOR_ID} from '../workloads/lombScargle/math';

export interface WorkloadCapability {
  workloadID:string;
  executionBackends:string[];
  validatorID:string;
}
export interface Capabilities {
  platform:string;
  hardwareIdentifier:string;
  gpuName:string;
  processorCount:number;
  memoryGB:number;
  computeBackends:string[];
  workloads:WorkloadCapability[];
}
export interface ResultReceipt {accepted:boolean; message:string}

export function browserCapabilities(gpuName='WebGPU'):Capabilities {
  const workload = (workloadID:string):WorkloadCapability => ({
    workloadID, executionBackends:['webgpu'], validatorID:VALIDATOR_ID,
  });
  return {
    platform:'web', hardwareIdentifier:'webgpu', gpuName,
    processorCount:navigator.hardwareConcurrency||1,
    memoryGB:(navigator as Navigator&{deviceMemory?:number}).deviceMemory||1,
    computeBackends:['webgpu'],
    workloads:[workload(LOMB_SCARGLE), workload(LEGACY_LOMB_SCARGLE)],
  };
}

export class CoordinatorClient {
  constructor(private readonly base='') {}

  private async response(path:string, init?:RequestInit):Promise<Response> {
    let response:Response;
    try { response=await fetch(this.base+path,init); }
    catch(error) { throw new WorkerFailure('transport-unavailable',error instanceof Error?error.message:'Network unavailable'); }
    return response;
  }

  private async json(path:string,init?:RequestInit):Promise<unknown> {
    const response=await this.response(path,init);
    if(!response.ok) throw new WorkerFailure('transport-unavailable',`Coordinator HTTP ${response.status}`);
    return response.status===204?null:response.json();
  }

  register(nodeID:string,capabilities:Capabilities):Promise<unknown> {
    return this.json('/v1/nodes/register',this.post({nodeID,capabilities}));
  }

  async claim(nodeID:string,maxWorkUnits:number):Promise<WorkUnit[]> {
    const raw=await this.json('/v1/work/claim',this.post({nodeID,maxWorkUnits}));
    const list=Array.isArray(raw)?raw:(raw as {workUnits?:unknown[]}|null)?.workUnits??[];
    return list.map(decodeWorkUnit);
  }

  async dataset(projectID:string,datasetID:string) {
    return decodeDataset(await this.json(`/v1/projects/${encodeURIComponent(projectID)}/datasets/${encodeURIComponent(datasetID)}`));
  }

  async submit(result:WorkResult):Promise<ResultReceipt> {
    const response=await this.response(`/v1/work/${encodeURIComponent(result.workUnitID)}/result`,this.post(resultJSON(result)));
    let receipt:Partial<ResultReceipt>={};
    try { receipt=await response.json() as Partial<ResultReceipt>; } catch { /* malformed receipts are rejected below */ }
    const message=typeof receipt.message==='string'?receipt.message:`Coordinator HTTP ${response.status}`;
    if (!response.ok || receipt.accepted !== true) throw new WorkerFailure('workload-validation',message);
    return {accepted:true,message};
  }

  status():Promise<unknown> { return this.json('/v1/projects/current/status'); }

  private post(body:unknown):RequestInit {
    return {method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)};
  }
}
