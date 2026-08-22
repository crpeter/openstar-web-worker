export interface KeyValueStore {get(key:string):Promise<string|undefined>;set(key:string,value:string):Promise<void>}
export class IndexedDBStore implements KeyValueStore {
  private db():Promise<IDBDatabase>{return new Promise((resolve,reject)=>{const request=indexedDB.open('openstar-web-worker',1);request.onupgradeneeded=()=>request.result.createObjectStore('identity');request.onsuccess=()=>resolve(request.result);request.onerror=()=>reject(request.error)})}
  async get(key:string){const db=await this.db();return new Promise<string|undefined>((resolve,reject)=>{const r=db.transaction('identity').objectStore('identity').get(key);r.onsuccess=()=>resolve(r.result as string|undefined);r.onerror=()=>reject(r.error)})}
  async set(key:string,value:string){const db=await this.db();await new Promise<void>((resolve,reject)=>{const tx=db.transaction('identity','readwrite');tx.objectStore('identity').put(value,key);tx.oncomplete=()=>resolve();tx.onerror=()=>reject(tx.error)})}
}
export async function persistentNodeID(store:KeyValueStore):Promise<string>{const old=await store.get('node-id');if(old)return old;const id=crypto.randomUUID();await store.set('node-id',id);return id}
