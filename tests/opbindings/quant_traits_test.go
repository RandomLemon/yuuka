package opbindings

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/yuuka-ai/yuuka/tensor"
	"github.com/yuuka-ai/yuuka/tensor/quant"
)

var goConstByDefName = map[string]string{
	"F32": "F32", "F16": "F16", "BF16": "BF16", "Q4_0": "Q4_0", "Q4_1": "Q4_1",
	"Q5_0": "Q5_0", "Q5_1": "Q5_1", "Q8_0": "Q8_0", "Q8_1": "Q8_1", "Q2_0": "Q2_0",
	"Q2_K": "Q2_K", "Q3_K": "Q3_K", "Q4_K": "Q4_K", "Q5_K": "Q5_K", "Q6_K": "Q6_K",
	"Q8_K": "Q8_K", "IQ2_XXS": "IQ2XXS", "IQ2_XS": "IQ2XS", "IQ2_S": "IQ2S",
	"IQ3_XXS": "IQ3XXS", "IQ3_S": "IQ3S", "IQ1_S": "IQ1S", "IQ1_M": "IQ1M",
	"IQ4_NL": "IQ4NL", "IQ4_XS": "IQ4XS",
}

var dtypeByConst = map[string]tensor.DType{
	"F32": tensor.F32, "F16": tensor.F16, "BF16": tensor.BF16, "Q4_0": tensor.Q4_0, "Q4_1": tensor.Q4_1,
	"Q5_0": tensor.Q5_0, "Q5_1": tensor.Q5_1, "Q8_0": tensor.Q8_0, "Q8_1": tensor.Q8_1, "Q2_0": tensor.Q2_0,
	"Q2_K": tensor.Q2_K, "Q3_K": tensor.Q3_K, "Q4_K": tensor.Q4_K, "Q5_K": tensor.Q5_K, "Q6_K": tensor.Q6_K,
	"Q8_K": tensor.Q8_K, "IQ2XXS": tensor.IQ2XXS, "IQ2XS": tensor.IQ2XS, "IQ2S": tensor.IQ2S,
	"IQ3XXS": tensor.IQ3XXS, "IQ3S": tensor.IQ3S, "IQ1S": tensor.IQ1S, "IQ1M": tensor.IQ1M,
	"IQ4NL": tensor.IQ4NL, "IQ4XS": tensor.IQ4XS,
}

// quantTraitsLiteral parses one generated QuantTraits composite literal into
// field name -> raw source token value. Omitted fields are zero values.
type quantTraitsLiteral struct {
	blockElems, blockBytes int64
	dtypeConst             string
	fields                 map[string]string
}

func parseGeneratedTraits(t *testing.T, path string) map[string]quantTraitsLiteral {
	t.Helper()
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, path, nil, 0)
	if err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	out := map[string]quantTraitsLiteral{}
	ast.Inspect(f, func(n ast.Node) bool {
		vs, ok := n.(*ast.ValueSpec)
		if !ok || len(vs.Names) != 1 || vs.Names[0].Name != "quantTraitsByDType" || len(vs.Values) != 1 {
			return true
		}
		cl, ok := vs.Values[0].(*ast.CompositeLit)
		if !ok {
			t.Fatal("quantTraitsByDType value is not a composite literal")
		}
		for _, elt := range cl.Elts {
			kv, ok := elt.(*ast.KeyValueExpr)
			if !ok {
				t.Fatal("quantTraitsByDType entry is not KeyValueExpr")
			}
			keySel, ok := kv.Key.(*ast.SelectorExpr)
			if !ok {
				t.Fatal("map key is not a tensor.<Const> selector")
			}
			valCL, ok := kv.Value.(*ast.CompositeLit)
			if !ok {
				t.Fatalf("%s value is not CompositeLit", keySel.Sel.Name)
			}
			lit := quantTraitsLiteral{fields: map[string]string{}, dtypeConst: keySel.Sel.Name}
			for _, fieldElt := range valCL.Elts {
				fkv := fieldElt.(*ast.KeyValueExpr)
				fname := fkv.Key.(*ast.Ident).Name
				switch v := fkv.Value.(type) {
				case *ast.Ident: // bool or Decode const
					lit.fields[fname] = v.Name
				case *ast.BasicLit: // int or string literal
					lit.fields[fname] = v.Value
				case *ast.SelectorExpr: // tensor.<Const> for DType
					lit.fields[fname] = "tensor." + v.Sel.Name
				case *ast.CompositeLit: // tensor.Block{...}
					for _, be := range v.Elts {
						bkv := be.(*ast.KeyValueExpr)
						bname := bkv.Key.(*ast.Ident).Name
						bv, err := strconv.ParseInt(bkv.Value.(*ast.BasicLit).Value, 10, 64)
						if err != nil {
							t.Fatalf("block int literal: %v", err)
						}
						if bname == "Elements" {
							lit.blockElems = bv
						} else if bname == "Bytes" {
							lit.blockBytes = bv
						}
					}
				default:
					t.Fatalf("unexpected AST expr %T for field %s", v, fname)
				}
			}
			if _, dup := out[literalKey(t, lit)]; dup {
				t.Fatalf("duplicate generated trait %s", literalKey(t, lit))
			}
			out[literalKey(t, lit)] = lit
		}
		return false
	})
	return out
}

func literalKey(t *testing.T, lit quantTraitsLiteral) string {
	t.Helper()
	v, ok := lit.fields["DType"]
	if !ok {
		t.Fatalf("literal missing DType field: %+v", lit)
	}
	return strings.TrimPrefix(v, "tensor.")
}

// TestQuantTraitsMatchNativeAndGenerated checks the single-source native
// quant_traits.def against the Go hip trait map (parsed from generated source
// without cgo), the pure tensor block layout table, and quant.Supported.
func TestQuantTraitsMatchNativeAndGenerated(t *testing.T) {
	root := filepath.Join("..", "..")
	defData, err := os.ReadFile(filepath.Join(root, "backend", "hip", "bridge", "quant_traits.def"))
	if err != nil {
		t.Fatal(err)
	}
	goLits := parseGeneratedTraits(t, filepath.Join(root, "backend", "hip", "route", "quant_traits_gen.go"))
	decodeNames := []string{"UNSUP", "DENSE", "Q4", "Q5", "Q8", "KQUANT", "Q2", "IQ4", "IQCODE"}
	decodeConstNames := []string{
		"DecodeUnsupported", "DecodeDense", "DecodeQ4", "DecodeQ5", "DecodeQ8",
		"DecodeKQuant", "DecodeQ2", "DecodeIQ4", "DecodeIQCodebook",
	}

	boolFields := []struct {
		idx  int
		name string
	}{
		{2, "HIPDense"}, {3, "HIPMoE"}, {4, "Int8Matvec"}, {5, "Int8Digits"},
		{6, "MoEInt8Digits"}, {7, "MoEDP4A"}, {8, "F16Dense"}, {9, "F16Expert"},
	}
	intFields := []struct {
		idx  int
		name string
	}{
		{14, "DenseKAlign"}, {15, "StreamKAlign"}, {16, "MMQKAlign"}, {17, "MMQNAlign"},
		{18, "F16DenseKAlign"}, {19, "F16DenseNAlign"}, {20, "F16DenseMinRows"}, {21, "F16DenseMaxRows"},
		{22, "LMHeadMinOutputs"}, {23, "MoEKAlign"}, {24, "MoEMMQKAlign"}, {25, "MoEMMQNAlign"},
		{26, "MoEF16KAlign"}, {27, "MoEF16NAlign"}, {28, "MoEF16MinRows"}, {29, "MoEDP4AKAlign"}, {30, "MoEDP4ANAlign"},
	}

	checked := 0
	for _, line := range strings.Split(string(defData), "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		const prefix = "YUUKA_QUANT_TRAIT("
		if !strings.HasPrefix(line, prefix) || !strings.HasSuffix(line, ")") {
			t.Fatalf("malformed native trait line %q", line)
		}
		record := strings.Split(line[len(prefix):len(line)-1], ",")
		if len(record) != 31 {
			t.Fatalf("native trait line has %d fields, want 31", len(record))
		}
		for i := range record {
			record[i] = strings.Trim(strings.TrimSpace(record[i]), `"`)
		}
		defName := record[0]
		goConst, ok := goConstByDefName[defName]
		if !ok {
			t.Fatalf("no Go constant mapping for %s", defName)
		}
		dtype := dtypeByConst[goConst]
		lit, ok := goLits[goConst]
		if !ok {
			t.Fatalf("generated quantTraitsByDType missing %s", goConst)
		}
		// Block layout and CPU support parity with pure Go packages.
		block, err := dtype.BlockLayout()
		if err != nil {
			t.Fatalf("%s BlockLayout: %v", defName, err)
		}
		belem, _ := strconv.ParseInt(record[10], 10, 64)
		bbytes, _ := strconv.ParseInt(record[11], 10, 64)
		if block.Elements != belem || block.Bytes != bbytes {
			t.Errorf("%s tensor block %+v != native {%d %d}", defName, block, belem, bbytes)
		}
		if lit.blockElems != belem || lit.blockBytes != bbytes {
			t.Errorf("%s hip trait block {%d %d} != native {%d %d}", defName, lit.blockElems, lit.blockBytes, belem, bbytes)
		}
		wantCPU := record[1] == "1"
		if quant.Supported(dtype) != wantCPU {
			t.Errorf("%s quant.Supported=%v, native CPU=%v", defName, quant.Supported(dtype), wantCPU)
		}
		// HIP fields parity.
		boolOK := func(field string, want bool) bool {
			got, exists := lit.fields[field]
			if !exists {
				got = "false"
			}
			return got == fmt.Sprintf("%v", want)
		}
		for _, bf := range boolFields {
			if !boolOK(bf.name, record[bf.idx] == "1") {
				t.Errorf("%s field %s = %s, native %s", defName, bf.name, lit.fields[bf.name], record[bf.idx])
			}
		}
		for _, inf := range intFields {
			got := int64(0)
			if s, exists := lit.fields[inf.name]; exists {
				v, err := strconv.ParseInt(s, 10, 64)
				if err != nil {
					t.Fatalf("%s %s literal %q: %v", defName, inf.name, s, err)
				}
				got = v
			}
			want, _ := strconv.ParseInt(record[inf.idx], 10, 64)
			if got != want {
				t.Errorf("%s field %s = %d, native %d", defName, inf.name, got, want)
			}
		}
		decodeIdx := -1
		for i, dn := range decodeNames {
			if record[12] == dn {
				decodeIdx = i
			}
		}
		if decodeIdx < 0 {
			t.Fatalf("unknown decode kind %q", record[12])
		}
		gotDecode := lit.fields["Decode"]
		if gotDecode != decodeConstNames[decodeIdx] {
			t.Errorf("%s Decode = %s, want %s", defName, gotDecode, decodeConstNames[decodeIdx])
		}
		gotCB := ""
		if s, exists := lit.fields["Codebook"]; exists {
			gotCB, _ = strconv.Unquote(s)
		}
		if gotCB != record[13] {
			t.Errorf("%s Codebook = %q, want %q", defName, gotCB, record[13])
		}
		checked++
	}
	if checked != len(goLits) {
		t.Fatalf("native traits cover %d dtypes, generated Go covers %d", checked, len(goLits))
	}
}
