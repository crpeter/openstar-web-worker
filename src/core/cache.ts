export interface Disposable { destroy():void }

export class BoundedCache<T extends Disposable> {
  private readonly values = new Map<string, T>();

  constructor(private readonly limit:number) {
    if (limit < 1) throw new Error('Cache limit must be positive');
  }

  get(key:string):T|undefined {
    const value = this.values.get(key);
    if (value) {
      this.values.delete(key);
      this.values.set(key, value);
    }
    return value;
  }

  set(key:string, value:T):void {
    const replaced = this.values.get(key);
    if (replaced && replaced !== value) replaced.destroy();
    this.values.delete(key);
    this.values.set(key, value);
    while (this.values.size > this.limit) {
      const oldest = this.values.keys().next().value as string;
      this.values.get(oldest)?.destroy();
      this.values.delete(oldest);
    }
  }

  clear():void {
    for (const value of this.values.values()) value.destroy();
    this.values.clear();
  }

  get size():number { return this.values.size; }
}
