/** What the pipeline check says, without the internal name of the part it is about ("module.lora: LoRA: ..." is "LoRA: ..."). */
export const plainly = (text) => String(text || "").replace(/^module\.\w+: /, "");
