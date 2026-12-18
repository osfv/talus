// Requires the full local Python export, including the FP32 model and its fixtures.
import { checkParity, loadModel } from "./parity.mjs";

const earth = loadModel("talus-4", "../public/model/talus-4/");
checkParity(earth, "fp32", 2e-6);
