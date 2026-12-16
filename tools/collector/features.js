// MediaPipe FaceLandmarker 결과 → CONTRIBUTING.md "특징값 정의". 프론트에서 그대로 import 해서 씁니다.
// 입력은 좌우반전하지 않은 원본 카메라 프레임이어야 합니다.
import { FaceLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/wasm";
const MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

export async function createLandmarker() {
  const fileset = await FilesetResolver.forVisionTasks(WASM);
  return FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL },
    runningMode: "VIDEO",
    numFaces: 1,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
  });
}

const EMPTY = {
  facePresent: false, headYaw: null, headPitch: null, headRoll: null,
  leftEyeOpenness: null, rightEyeOpenness: null, irisOffsetX: null, irisOffsetY: null,
  mouthOpenness: null, faceSize: null,
};
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const round = (v, d = 3) => Math.round(v * 10 ** d) / 10 ** d;
const deg = (r) => (r * 180) / Math.PI;

// 변환 행렬(4x4, column-major). yaw: 사용자 오른쪽 +, pitch: 숙이면 −, roll: 사용자 오른쪽으로 기울이면 +
export function headPose(m) {
  const norm = (x, y, z) => { const n = Math.hypot(x, y, z); return [x / n, y / n, z / n]; };
  const up = norm(m[4], m[5], m[6]);
  const fwd = norm(m[8], m[9], m[10]);
  return {
    headYaw: round(deg(Math.atan2(-fwd[0], fwd[2])), 1),
    headPitch: round(deg(Math.asin(clamp(fwd[1], -1, 1))), 1),
    headRoll: round(deg(Math.atan2(-up[0], up[1])), 1),
  };
}

// 두 눈 평균. X: 사용자 오른쪽 +, Y: 위 + (CONTRIBUTING.md에 부호가 없어 정한 값. away_gaze와 확인 필요)
export function irisOffset(lm, w, h) {
  const eye = (iris, a, b) => {
    const p = (i) => [lm[i].x * w, lm[i].y * h];
    const [ix, iy] = p(iris), [ax, ay] = p(a), [bx, by] = p(b);
    // 눈꼬리를 잇는 축 기준이라 고개를 기울여도 값이 섞이지 않음. a는 화면 왼쪽 눈꼬리
    const half = Math.hypot(bx - ax, by - ay) / 2;
    const ux = (bx - ax) / (2 * half), uy = (by - ay) / (2 * half);
    const dx = ix - (ax + bx) / 2, dy = iy - (ay + by) / 2;
    return [-(dx * ux + dy * uy) / half, (dx * uy - dy * ux) / half];
  };
  const r = eye(468, 33, 133);  // 사용자 오른눈
  const l = eye(473, 362, 263); // 사용자 왼눈
  return {
    irisOffsetX: round(clamp((r[0] + l[0]) / 2, -1, 1)),
    irisOffsetY: round(clamp((r[1] + l[1]) / 2, -1, 1)),
  };
}

export function toFeatures(result, width, height) {
  const lm = result.faceLandmarks?.[0];
  const matrix = result.facialTransformationMatrixes?.[0]?.data;
  const shapes = result.faceBlendshapes?.[0]?.categories;
  if (!lm || !matrix || !shapes) return { ...EMPTY };
  const s = Object.fromEntries(shapes.map((c) => [c.categoryName, c.score]));
  const xs = lm.map((p) => p.x), ys = lm.map((p) => p.y);
  const area = (Math.max(...xs) - Math.min(...xs)) * (Math.max(...ys) - Math.min(...ys));
  return {
    facePresent: true,
    ...headPose(matrix),
    leftEyeOpenness: round(1 - s.eyeBlinkLeft),
    rightEyeOpenness: round(1 - s.eyeBlinkRight),
    ...irisOffset(lm, width, height),
    mouthOpenness: round(s.jawOpen),
    faceSize: round(clamp(area, 0, 1)), // 얼굴 사각형 넓이 / 화면 넓이
  };
}
