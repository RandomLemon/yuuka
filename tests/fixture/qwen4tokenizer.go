package fixture

// WriteTinyQwen4Tokenizer writes a byte-level vocabulary for the qwen4
// pre-tokenizer: the 256 byte tokens, one merged space-prefixed piece, and one
// control token. The merge table is empty, so a pre-token only becomes a single
// token through the whole-piece lookup that ignore_merges adds.
func WriteTinyQwen4Tokenizer(path string) error {
	b := newBuilder()
	tokens := append(byteTokens(), byteTokens()[32]+"hello", "<|endoftext|>")
	types := make([]int64, len(tokens))
	types[len(tokens)-1] = 3 // Control tokens are matched literally.
	b.addMetadata("tokenizer.ggml.model", stringValue("gpt2"))
	b.addMetadata("tokenizer.ggml.pre", stringValue("qwen4"))
	b.addMetadata("tokenizer.ggml.tokens", stringArrayValue(tokens))
	b.addMetadata("tokenizer.ggml.merges", stringArrayValue(nil))
	b.addMetadata("tokenizer.ggml.token_type", intArrayValue(types))
	b.addMetadata("tokenizer.ggml.eos_token_id", uintValue(uint64(len(tokens)-1)))
	b.addMetadata("tokenizer.chat_template",
		stringValue("<|im_start|> Reasoning effort is set to Reasoning effort is set to "))
	return b.write(path)
}
