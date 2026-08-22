struct Params { sampleCount:u32, frequencyCount:u32, startFrequency:f32, frequencyStep:f32 }
@group(0) @binding(0) var<storage,read> coordinates:array<f32>;
@group(0) @binding(1) var<storage,read> values:array<f32>;
@group(0) @binding(2) var<storage,read_write> powers:array<f32>;
@group(0) @binding(3) var<uniform> params:Params;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){let k=id.x;if(k>=params.frequencyCount){return;}let frequency=params.startFrequency+f32(k)*params.frequencyStep;let omega=2.0*3.141592653589793*frequency;var totalValueSquared=0.0;var s2=0.0;var c2=0.0;for(var i=0u;i<params.sampleCount;i++){let value=values[i];totalValueSquared+=value*value;s2+=sin(2.0*omega*coordinates[i]);c2+=cos(2.0*omega*coordinates[i]);}let tau=atan2(s2,c2)/(2.0*omega);var yc=0.0;var ys=0.0;var cc=0.0;var ss=0.0;for(var i=0u;i<params.sampleCount;i++){let a=omega*(coordinates[i]-tau);let c=cos(a);let s=sin(a);let value=values[i];yc+=value*c;ys+=value*s;cc+=c*c;ss+=s*s;}powers[k]=((yc*yc/cc)+(ys*ys/ss))/totalValueSquared;}
