import type {Dataset, WorkPayload} from '../../core/types';
import {WorkerFailure} from '../../core/errors';

export const VALIDATOR_ID='openstar.lomb-scargle.local-double.v1';
export const POWER_ABSOLUTE_TOLERANCE=5e-5;
export const POWER_RELATIVE_TOLERANCE=0.01;
export const LOCAL_MAXIMUM_RELATIVE_TOLERANCE=0.01;

export function gpuFrequency(payload:WorkPayload, localIndex:number):number {
  return Math.fround(Math.fround(payload.startFrequency)+Math.fround(localIndex)*Math.fround(payload.frequencyStep));
}

export function validatorFrequency(payload:WorkPayload, localIndex:number):number {
  return Number(Math.fround(payload.startFrequency))+Number(localIndex)*Number(Math.fround(payload.frequencyStep));
}

export function frequencyGrid(payload:WorkPayload):Float32Array {
  return Float32Array.from({length:payload.frequencyCount},(_,index)=>gpuFrequency(payload,index));
}

export function float32TotalValueSquared(values:Float32Array):number {
  let total=0;
  for(const value of values)total=Math.fround(total+Math.fround(value*value));
  if(!Number.isFinite(total)||!(total>0))throw new WorkerFailure('invalid-input','Dataset has invalid Float32 total value squared');
  return total;
}

export function powerFromSums(sumYCos:number,sumYSin:number,sumCosSquared:number,sumSinSquared:number,totalValueSquared:number):number {
  if (!(sumCosSquared>0) || !(sumSinSquared>0) || !(totalValueSquared>0)) return 0;
  return ((sumYCos*sumYCos/sumCosSquared)+(sumYSin*sumYSin/sumSinSquared))/totalValueSquared;
}

export function lombScarglePower(dataset:Dataset,frequency:number):number {
  const {coordinates,values}=dataset;
  if(coordinates.length!==values.length||coordinates.length<3)throw new WorkerFailure('invalid-input','Invalid dataset');
  let totalValueSquared=0,sumSin2OmegaT=0,sumCos2OmegaT=0;
  const omega=2*Math.PI*frequency;
  for(let index=0;index<coordinates.length;index++) {
    totalValueSquared+=values[index]*values[index];
    sumSin2OmegaT+=Math.sin(2*omega*coordinates[index]);
    sumCos2OmegaT+=Math.cos(2*omega*coordinates[index]);
  }
  let tau=0;
  if(omega>0)tau=Math.atan2(sumSin2OmegaT,sumCos2OmegaT)/(2*omega);
  let sumYCos=0,sumYSin=0,sumCosSquared=0,sumSinSquared=0;
  for(let index=0;index<coordinates.length;index++) {
    const angle=omega*(coordinates[index]-tau),cosine=Math.cos(angle),sine=Math.sin(angle);
    sumYCos+=values[index]*cosine;sumYSin+=values[index]*sine;
    sumCosSquared+=cosine*cosine;sumSinSquared+=sine*sine;
  }
  return powerFromSums(sumYCos,sumYSin,sumCosSquared,sumSinSquared,totalValueSquared);
}

export function cpuPowers(dataset:Dataset,payload:WorkPayload):Float64Array {
  return Float64Array.from({length:payload.frequencyCount},(_,index)=>lombScarglePower(dataset,validatorFrequency(payload,index)));
}

export interface BestResult {bestFrequency:number;bestPower:number;bestFrequencyIndex:number}
export function reduceBest(powers:ArrayLike<number>,payload:WorkPayload):BestResult {
  let power=-Infinity,index=-1;
  for(let candidate=0;candidate<powers.length;candidate++)if(Number.isFinite(powers[candidate])&&powers[candidate]>power){power=powers[candidate];index=candidate}
  if(index<0)throw new WorkerFailure('workload-validation','No finite GPU result');
  return {bestFrequency:gpuFrequency(payload,index),bestPower:power,bestFrequencyIndex:payload.frequencyStartIndex+index};
}

export interface ValidationPayload {
  validatorID:string;passed:true;gpuWinningLocalIndex:number;gpuWinningFrequencyIndex:number;
  cpuBestLocalIndex:number;cpuPowerAtBackendWinner:number;absolutePowerError:number;
  allowedPowerError:number;validatedFrequencyIndices:number[];validationDurationSeconds:number;
}

export function validateBest(dataset:Dataset,payload:WorkPayload,best:BestResult):ValidationPayload {
  const validationStart=performance.now();
  const gpuLocalIndex=best.bestFrequencyIndex-payload.frequencyStartIndex;
  if(gpuLocalIndex<0||gpuLocalIndex>=payload.frequencyCount)throw new WorkerFailure('workload-validation','Winning bin is outside the work unit');
  const first=Math.max(0,gpuLocalIndex-1),last=Math.min(payload.frequencyCount-1,gpuLocalIndex+1);
  const localPowers=new Map<number,number>();
  for(let index=first;index<=last;index++)localPowers.set(index,lombScarglePower(dataset,validatorFrequency(payload,index)));
  const cpuPowerAtBackendWinner=localPowers.get(gpuLocalIndex)!;
  const absolutePowerError=Math.abs(cpuPowerAtBackendWinner-best.bestPower);
  const allowedPowerError=Math.max(POWER_ABSOLUTE_TOLERANCE,Math.abs(cpuPowerAtBackendWinner)*POWER_RELATIVE_TOLERANCE);
  if(!Number.isFinite(best.bestPower)||absolutePowerError>allowedPowerError)throw new WorkerFailure('workload-validation',`GPU power failed ${VALIDATOR_ID} (${best.bestPower} vs ${cpuPowerAtBackendWinner})`);
  let cpuBestLocalIndex=first,cpuBestPower=localPowers.get(first)!;
  for(let index=first+1;index<=last;index++){const power=localPowers.get(index)!;if(power>cpuBestPower){cpuBestPower=power;cpuBestLocalIndex=index}}
  const localAllowed=Math.max(POWER_ABSOLUTE_TOLERANCE,Math.abs(cpuBestPower)*LOCAL_MAXIMUM_RELATIVE_TOLERANCE);
  if(cpuBestPower-cpuPowerAtBackendWinner>localAllowed)throw new WorkerFailure('workload-validation','GPU winning bin is not consistent with the Float64 local maximum');
  return {
    validatorID:VALIDATOR_ID,passed:true,gpuWinningLocalIndex:gpuLocalIndex,
    gpuWinningFrequencyIndex:best.bestFrequencyIndex,cpuBestLocalIndex,
    cpuPowerAtBackendWinner,absolutePowerError,allowedPowerError,
    validatedFrequencyIndices:[...localPowers.keys()].map(index=>payload.frequencyStartIndex+index),
    validationDurationSeconds:(performance.now()-validationStart)/1000,
  };
}
