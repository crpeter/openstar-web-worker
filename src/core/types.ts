export const LOMB_SCARGLE = 'openstar.lomb-scargle.v1';
export const LEGACY_LOMB_SCARGLE = 'openstar.tess-period-search.v1';
export type LifecycleState='IDLE'|'INITIALIZING_WEBGPU'|'REGISTERING'|'READY'|'CLAIMING'|'FETCHING_DATASET'|'COMPUTING'|'VALIDATING'|'SUBMITTING'|'BACKOFF'|'STOPPED'|'ERROR';
export type FailureKind='execution'|'workload-validation'|'invalid-input'|'environment-unavailable'|'transport-unavailable'|'unsupported-workload'|'unknown';
export interface WorkPayload {frequencyStartIndex:number;startFrequency:number;frequencyStep:number;frequencyCount:number}
export interface WorkUnit {id:string;projectID:string;workloadID:string;datasetID:string;payload:WorkPayload}
export interface Dataset {coordinates:Float32Array;values:Float32Array}
export interface WorkResult {workUnitID:string;nodeID:string;status:'completed'|'failed';duration:number;payload:Record<string,unknown>;errorMessage?:string;failureKind?:FailureKind}
export interface GpuResult {powers:Float32Array;durationSeconds:number}
export interface PreparedDataset {dataset:Dataset; destroy():void}
export interface ComputeBatch {children:WorkPayload[]}
export interface ComputeBackend {
  name:string;
  prepare(dataset:Dataset):Promise<PreparedDataset>;
  compute(dataset:PreparedDataset,batch:ComputeBatch,signal:AbortSignal):Promise<GpuResult>;
  destroy():void;
}
