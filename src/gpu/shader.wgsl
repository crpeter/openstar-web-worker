struct Params { sampleCount:u32, frequencyCount:u32, childCount:u32, padding:u32, totalValueSquared:f32 }
@group(0) @binding(0) var<storage,read> coordinates:array<f32>;
@group(0) @binding(1) var<storage,read> values:array<f32>;
@group(0) @binding(2) var<storage,read_write> powers:array<f32>;
@group(0) @binding(3) var<uniform> params:Params;
@group(0) @binding(4) var<storage,read> childStarts:array<f32>;
@group(0) @binding(5) var<storage,read> childSteps:array<f32>;
@group(0) @binding(6) var<storage,read> childEndOffsets:array<u32>;

@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){
  let globalIndex=id.x;
  if(globalIndex>=params.frequencyCount){return;}
  var child=0u;
  var childStartOffset=0u;
  loop {
    if(globalIndex<childEndOffsets[child]){break;}
    childStartOffset=childEndOffsets[child];
    child+=1u;
  }
  let localIndex=globalIndex-childStartOffset;
  let frequency=childStarts[child]+f32(localIndex)*childSteps[child];
  let omega=2.0*3.141592653589793*frequency;
  var sumSin2OmegaT=0.0;
  var sumCos2OmegaT=0.0;
  for(var i=0u;i<params.sampleCount;i++){sumSin2OmegaT+=sin(2.0*omega*coordinates[i]);sumCos2OmegaT+=cos(2.0*omega*coordinates[i]);}
  var tau=0.0;
  if(omega>0.0){tau=atan2(sumSin2OmegaT,sumCos2OmegaT)/(2.0*omega);}
  var sumYCos=0.0;var sumYSin=0.0;var sumCosSquared=0.0;var sumSinSquared=0.0;
  for(var i=0u;i<params.sampleCount;i++){let angle=omega*(coordinates[i]-tau);let cosine=cos(angle);let sine=sin(angle);let value=values[i];sumYCos+=value*cosine;sumYSin+=value*sine;sumCosSquared+=cosine*cosine;sumSinSquared+=sine*sine;}
  var power=0.0;
  if(sumCosSquared>0.0&&sumSinSquared>0.0&&params.totalValueSquared>0.0){power=((sumYCos*sumYCos/sumCosSquared)+(sumYSin*sumYSin/sumSinSquared))/params.totalValueSquared;}
  powers[globalIndex]=power;
}
