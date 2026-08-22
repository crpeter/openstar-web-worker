import type { Dataset,WorkPayload } from '../../core/types';import { WorkerFailure } from '../../core/errors';
export const VALIDATOR_ID = 'openstar.lomb-scargle.local-double.v1';
export const POWER_RELATIVE_TOLERANCE = 0.002;
export const POWER_ABSOLUTE_TOLERANCE = 1e-5;
export function frequencyGrid(p:WorkPayload){return Float32Array.from({length:p.frequencyCount},(_,i)=>Math.fround(Math.fround(p.startFrequency)+Math.fround(i)*Math.fround(p.frequencyStep)))}
export function lombScarglePower(dataset:Dataset,frequency:number):number{const {coordinates:x,values:y}=dataset,n=x.length;if(n!==y.length||n<3)throw new WorkerFailure('invalid-input','Invalid dataset');let totalValueSquared=0,s2=0,c2=0;const omega=2*Math.PI*frequency;for(let i=0;i<n;i++){totalValueSquared+=y[i]*y[i];s2+=Math.sin(2*omega*x[i]);c2+=Math.cos(2*omega*x[i])}if(!(totalValueSquared>0))throw new WorkerFailure('invalid-input','Dataset has zero total squared value');const tau=Math.atan2(s2,c2)/(2*omega);let yc=0,ys=0,cc=0,ss=0;for(let i=0;i<n;i++){const a=omega*(x[i]-tau),c=Math.cos(a),s=Math.sin(a);yc+=y[i]*c;ys+=y[i]*s;cc+=c*c;ss+=s*s}return ((yc*yc/cc)+(ys*ys/ss))/totalValueSquared}
export function cpuPowers(dataset:Dataset,p:WorkPayload){return Float64Array.from(frequencyGrid(p),f=>lombScarglePower(dataset,f))}
export interface BestResult{bestFrequency:number;bestPower:number;bestFrequencyIndex:number}
export function reduceBest(powers:ArrayLike<number>,p:WorkPayload):BestResult{let power=-Infinity,index=-1;for(let i=0;i<powers.length;i++)if(Number.isFinite(powers[i])&&powers[i]>power){power=powers[i];index=i}if(index<0)throw new WorkerFailure('workload-validation','No finite GPU result');return{bestFrequency:frequencyGrid(p)[index],bestPower:power,bestFrequencyIndex:p.frequencyStartIndex+index}}
export interface ValidationPayload {validatorID:string;validatedFrequencyIndices:number[];cpuPower:number;powerAbsoluteError:number}
export function validateBest(dataset:Dataset,p:WorkPayload,best:BestResult):ValidationPayload {
  const localIndex = best.bestFrequencyIndex - p.frequencyStartIndex;
  if (localIndex < 0 || localIndex >= p.frequencyCount) throw new WorkerFailure('workload-validation','Winning bin is outside the work unit');
  const first = Math.max(0, localIndex - 1), last = Math.min(p.frequencyCount - 1, localIndex + 1);
  const grid = frequencyGrid(p), powers:number[] = [], indices:number[] = [];
  for (let index=first; index<=last; index++) { powers.push(lombScarglePower(dataset, grid[index])); indices.push(p.frequencyStartIndex + index); }
  const candidate = powers[localIndex - first], tolerance = Math.max(POWER_ABSOLUTE_TOLERANCE, Math.abs(candidate)*POWER_RELATIVE_TOLERANCE);
  const error = Math.abs(candidate - best.bestPower);
  if (!Number.isFinite(best.bestPower) || error > tolerance) throw new WorkerFailure('workload-validation',`GPU power failed ${VALIDATOR_ID} (${best.bestPower} vs ${candidate})`);
  const localMaximum = Math.max(...powers);
  if (candidate + Math.max(POWER_ABSOLUTE_TOLERANCE, Math.abs(localMaximum)*POWER_RELATIVE_TOLERANCE) < localMaximum) throw new WorkerFailure('workload-validation','GPU winning bin is not the Float64 local maximum');
  return {validatorID:VALIDATOR_ID,validatedFrequencyIndices:indices,cpuPower:candidate,powerAbsoluteError:error};
}
