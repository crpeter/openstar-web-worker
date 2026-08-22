import shader from './shader.wgsl?raw';
import type {ComputeBackend, Dataset, GpuResult, PreparedDataset, WorkPayload} from '../core/types';
import {WorkerFailure} from '../core/errors';

interface WebGpuPreparedDataset extends PreparedDataset {
  coordinatesBuffer:GPUBuffer;
  valuesBuffer:GPUBuffer;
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
    const coordinatesBuffer = this.upload(dataset.coordinates, GPUBufferUsage.STORAGE);
    const valuesBuffer = this.upload(dataset.values, GPUBufferUsage.STORAGE);
    return {
      dataset,
      coordinatesBuffer,
      valuesBuffer,
      destroy:() => { coordinatesBuffer.destroy(); valuesBuffer.destroy(); },
    };
  }

  async compute(prepared:PreparedDataset, payload:WorkPayload, signal:AbortSignal):Promise<GpuResult> {
    if (signal.aborted) throw new DOMException('Stopped', 'AbortError');
    const dataset = prepared as WebGpuPreparedDataset;
    const outputSize = payload.frequencyCount * Float32Array.BYTES_PER_ELEMENT;
    const output = this.device.createBuffer({size:outputSize, usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
    const readback = this.device.createBuffer({size:outputSize, usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    const parameters = new ArrayBuffer(16), view = new DataView(parameters);
    view.setUint32(0, dataset.dataset.coordinates.length, true);
    view.setUint32(4, payload.frequencyCount, true);
    view.setFloat32(8, payload.startFrequency, true);
    view.setFloat32(12, payload.frequencyStep, true);
    const parameterBuffer = this.upload(new Uint8Array(parameters), GPUBufferUsage.UNIFORM);
    const bindGroup = this.device.createBindGroup({
      layout:this.pipeline.getBindGroupLayout(0),
      entries:[dataset.coordinatesBuffer,dataset.valuesBuffer,output,parameterBuffer]
        .map((buffer,binding)=>({binding,resource:{buffer}})),
    });
    const encoder = this.device.createCommandEncoder(), pass = encoder.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(payload.frequencyCount/64));
    pass.end();
    encoder.copyBufferToBuffer(output, 0, readback, 0, outputSize);
    const start = performance.now();
    this.device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const powers = new Float32Array(readback.getMappedRange().slice(0));
    const durationSeconds = (performance.now()-start)/1000;
    readback.unmap();
    output.destroy(); readback.destroy(); parameterBuffer.destroy();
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
