import shader from './shader.wgsl?raw';
import type {ComputeBackend, ComputeBatch, Dataset, GpuResult, PreparedDataset} from '../core/types';
import {WorkerFailure} from '../core/errors';
import {float32TotalValueSquared} from '../workloads/lombScargle/math';

interface WebGpuPreparedDataset extends PreparedDataset {
  coordinatesBuffer:GPUBuffer;
  valuesBuffer:GPUBuffer;
  totalValueSquared:number;
}

export class WebGpuBackend implements ComputeBackend {
  readonly name = 'WebGPU';

  private constructor(
    private readonly device:GPUDevice,
    private readonly pipeline:GPUComputePipeline,
  ) {}

  static async create(onLost:()=>void):Promise<WebGpuBackend> {
    if (!navigator.gpu) throw new WorkerFailure('environment-unavailable', 'WebGPU is unavailable');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new WorkerFailure('environment-unavailable', 'No WebGPU adapter');
    const device = await adapter.requestDevice();
    const pipeline = device.createComputePipeline({
      layout:'auto',
      compute:{module:device.createShaderModule({code:shader}), entryPoint:'main'},
    });
    void device.lost.then(onLost);
    return new WebGpuBackend(device, pipeline);
  }

  async prepare(dataset:Dataset):Promise<WebGpuPreparedDataset> {
    const totalValueSquared=float32TotalValueSquared(dataset.values);
    const coordinatesBuffer = this.upload(dataset.coordinates, GPUBufferUsage.STORAGE);
    const valuesBuffer = this.upload(dataset.values, GPUBufferUsage.STORAGE);
    return {
      dataset,
      coordinatesBuffer,
      valuesBuffer,
      totalValueSquared,
      destroy:() => { coordinatesBuffer.destroy(); valuesBuffer.destroy(); },
    };
  }

  async compute(prepared:PreparedDataset, batch:ComputeBatch, signal:AbortSignal):Promise<GpuResult> {
    if (signal.aborted) throw new DOMException('Stopped', 'AbortError');
    const dataset = prepared as WebGpuPreparedDataset;
    if(!batch.children.length)throw new WorkerFailure('invalid-input','Compute batch is empty');
    const frequencyCount=batch.children.reduce((sum,child)=>sum+child.frequencyCount,0);
    const outputSize = frequencyCount * Float32Array.BYTES_PER_ELEMENT;
    const output = this.device.createBuffer({size:outputSize, usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
    const readback = this.device.createBuffer({size:outputSize, usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    const parameters = new ArrayBuffer(32), view = new DataView(parameters);
    view.setUint32(0, dataset.dataset.coordinates.length, true);
    view.setUint32(4, frequencyCount, true);
    view.setUint32(8, batch.children.length, true);
    view.setFloat32(16, dataset.totalValueSquared, true);
    const parameterBuffer = this.upload(new Uint8Array(parameters), GPUBufferUsage.UNIFORM);
    const childStarts=this.upload(Float32Array.from(batch.children,child=>child.startFrequency),GPUBufferUsage.STORAGE);
    const childSteps=this.upload(Float32Array.from(batch.children,child=>child.frequencyStep),GPUBufferUsage.STORAGE);
    let end=0;
    const childEndOffsets=this.upload(Uint32Array.from(batch.children,child=>(end+=child.frequencyCount)),GPUBufferUsage.STORAGE);
    const bindGroup = this.device.createBindGroup({
      layout:this.pipeline.getBindGroupLayout(0),
      entries:[dataset.coordinatesBuffer,dataset.valuesBuffer,output,parameterBuffer,childStarts,childSteps,childEndOffsets]
        .map((buffer,binding)=>({binding,resource:{buffer}})),
    });
    const encoder = this.device.createCommandEncoder(), pass = encoder.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(frequencyCount/64));
    pass.end();
    encoder.copyBufferToBuffer(output, 0, readback, 0, outputSize);
    const start = performance.now();
    this.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const powers = new Float32Array(readback.getMappedRange().slice(0));
    const durationSeconds = (performance.now()-start)/1000;
    readback.unmap();
    output.destroy();readback.destroy();parameterBuffer.destroy();childStarts.destroy();childSteps.destroy();childEndOffsets.destroy();
    if (signal.aborted) throw new DOMException('Stopped', 'AbortError');
    return {powers,durationSeconds};
  }

  destroy():void { this.device.destroy(); }

  private upload(data:ArrayBufferView, type:GPUBufferUsageFlags):GPUBuffer {
    const buffer = this.device.createBuffer({
      size:(data.byteLength+3)&~3,
      usage:type|GPUBufferUsage.COPY_DST,
      mappedAtCreation:true,
    });
    new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data.buffer,data.byteOffset,data.byteLength));
    buffer.unmap();
    return buffer;
  }
}
