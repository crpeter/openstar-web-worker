import type { WorkPayload, WorkUnit } from './types';

export function areContiguous(previous:WorkUnit, next:WorkUnit):boolean {
  const expectedIndex = previous.payload.frequencyStartIndex + previous.payload.frequencyCount;
  const expectedFrequency = Math.fround(
    Math.fround(previous.payload.startFrequency) +
    Math.fround(previous.payload.frequencyCount) * Math.fround(previous.payload.frequencyStep),
  );
  return previous.projectID === next.projectID &&
    previous.datasetID === next.datasetID &&
    previous.workloadID === next.workloadID &&
    previous.payload.frequencyStep === next.payload.frequencyStep &&
    expectedIndex === next.payload.frequencyStartIndex &&
    expectedFrequency === Math.fround(next.payload.startFrequency);
}

export function contiguousBatches(units:WorkUnit[], maxFrequencies=65_536):WorkUnit[][] {
  const batches:WorkUnit[][] = [];
  for (const unit of units) {
    const batch = batches.at(-1);
    const count = batch?.reduce((sum, item) => sum + item.payload.frequencyCount, 0) ?? 0;
    if (batch && count + unit.payload.frequencyCount <= maxFrequencies && areContiguous(batch.at(-1)!, unit)) batch.push(unit);
    else batches.push([unit]);
  }
  return batches;
}

export function fusedPayload(batch:WorkUnit[]):WorkPayload {
  if (!batch.length || batch.some((unit, index) => index > 0 && !areContiguous(batch[index - 1], unit))) {
    throw new Error('Cannot fuse a noncontiguous batch');
  }
  return {...batch[0].payload, frequencyCount:batch.reduce((sum, unit) => sum + unit.payload.frequencyCount, 0)};
}
export function childPayloads(batch:WorkUnit[]):WorkPayload[] {
  fusedPayload(batch);
  return batch.map(unit=>({...unit.payload}));
}
export class AdaptiveBatchController {
  private smoothedSeconds:number|undefined;
  private softOverruns=0;
  private fastSamples=0;
  private cooldown=0;

  constructor(public size=1,private readonly maximum=128) {}

  observe(durationSeconds:number):number {
    this.smoothedSeconds=this.smoothedSeconds===undefined?durationSeconds:this.smoothedSeconds*.75+durationSeconds*.25;
    if(durationSeconds>.075) {
      this.size=Math.max(1,Math.floor(this.size/2));
      this.softOverruns=0;this.fastSamples=0;this.cooldown=4;
      return this.size;
    }
    if(durationSeconds>.06) {
      this.softOverruns++;
      this.fastSamples=0;
      if(this.softOverruns>=2){this.size=Math.max(1,Math.floor(this.size/2));this.softOverruns=0;this.cooldown=3;}
      return this.size;
    }
    this.softOverruns=0;
    if(this.cooldown>0){this.cooldown--;this.fastSamples=0;return this.size;}
    if(this.smoothedSeconds<.035) {
      this.fastSamples++;
      if(this.fastSamples>=3){this.size=Math.min(this.maximum,this.size+1);this.fastSamples=0;}
    } else this.fastSamples=0;
    return this.size;
  }

  get smoothedDurationSeconds():number|undefined{return this.smoothedSeconds;}
}

export function adaptBatchSize(current:number,durationSeconds:number,max=128):number {
  return new AdaptiveBatchController(current,max).observe(durationSeconds);
}
