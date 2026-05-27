const fs = require('fs');
const path = require('path');

const gltfPath = path.join(__dirname, '../frontend/public/static_drone/scene.gltf');
const binPath = path.join(__dirname, '../frontend/public/static_drone/scene.bin');

function bytesPerComponent(componentType) {
  switch(componentType) {
    case 5120: return 1; // BYTE
    case 5121: return 1; // UNSIGNED_BYTE
    case 5122: return 2; // SHORT
    case 5123: return 2; // UNSIGNED_SHORT
    case 5125: return 4; // UNSIGNED_INT
    case 5126: return 4; // FLOAT
    default: return null;
  }
}

function componentsCount(type) {
  switch(type) {
    case 'SCALAR': return 1;
    case 'VEC2': return 2;
    case 'VEC3': return 3;
    case 'VEC4': return 4;
    case 'MAT2': return 4;
    case 'MAT3': return 9;
    case 'MAT4': return 16;
    default: return null;
  }
}

function main() {
  if (!fs.existsSync(gltfPath)) {
    console.error('gltf not found:', gltfPath);
    process.exit(2);
  }
  if (!fs.existsSync(binPath)) {
    console.error('bin not found:', binPath);
    process.exit(2);
  }

  const gltf = JSON.parse(fs.readFileSync(gltfPath, 'utf8'));
  const binStat = fs.statSync(binPath);
  const binLength = binStat.size;
  console.log('scene.bin length:', binLength);

  const buffers = gltf.buffers || [];
  const bufferViews = gltf.bufferViews || [];
  const accessors = gltf.accessors || [];

  // Check buffer byteLength
  for (let i = 0; i < buffers.length; i++) {
    const b = buffers[i];
    if (b.byteLength > binLength) {
      console.warn(`Buffer ${i} byteLength (${b.byteLength}) larger than actual .bin (${binLength})`);
    }
  }

  // Check bufferViews within buffer
  for (let i = 0; i < bufferViews.length; i++) {
    const bv = bufferViews[i];
    const offset = bv.byteOffset || 0;
    const blen = bv.byteLength || 0;
    if (offset + blen > binLength) {
      console.error(`bufferView ${i} overflows .bin: offset=${offset} byteLength=${blen} end=${offset+blen} binLength=${binLength}`);
      // continue checking others
    }
  }

  // Check accessors
  let foundBad = false;
  for (let i = 0; i < accessors.length; i++) {
    const a = accessors[i];
    const bvIndex = a.bufferView;
    if (bvIndex == null) continue; // sparse or other
    const bv = bufferViews[bvIndex];
    if (!bv) {
      console.error(`accessor ${i} references missing bufferView ${bvIndex}`);
      foundBad = true;
      continue;
    }
    const bvOffset = bv.byteOffset || 0;
    const accessorOffset = a.byteOffset || 0;
    const compCount = componentsCount(a.type);
    const bpc = bytesPerComponent(a.componentType);
    if (compCount == null || bpc == null) {
      console.error(`accessor ${i} has unknown type/componentType: type=${a.type} componentType=${a.componentType}`);
      foundBad = true;
      continue;
    }
    const expectedBytes = a.count * compCount * bpc;
    const accessorStart = bvOffset + accessorOffset;
    const accessorEnd = accessorStart + expectedBytes;
    if (accessorEnd > (bvOffset + bv.byteLength)) {
      console.error(`accessor ${i} overflows its bufferView ${bvIndex}: accessorEnd=${accessorEnd} bufferViewEnd=${bvOffset + bv.byteLength} expectedBytes=${expectedBytes} count=${a.count} compCount=${compCount} bpc=${bpc}`);
      foundBad = true;
    }
    if (accessorEnd > binLength) {
      console.error(`accessor ${i} overflows .bin: accessorEnd=${accessorEnd} binLength=${binLength}`);
      foundBad = true;
    }
  }

  if (!foundBad) {
    console.log('No accessor/bufferView overflows detected.');
  } else {
    console.log('Validation completed with errors.');
  }
}

main();
