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
export function adaptBatchSize(current:number,durationSeconds:number,max=8){return durationSeconds>.75?Math.max(1,Math.floor(current/2)):durationSeconds<.2?Math.min(max,current+1):current}
