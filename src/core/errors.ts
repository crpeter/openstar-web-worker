import type { FailureKind } from './types';
export class WorkerFailure extends Error { constructor(public readonly kind:FailureKind,message:string){super(message)} }
export function classifyError(error:unknown):FailureKind {
  if(error instanceof WorkerFailure)return error.kind;
  if(error instanceof TypeError && /fetch|network/i.test(error.message))return 'transport-unavailable';
  return 'unknown';
}
