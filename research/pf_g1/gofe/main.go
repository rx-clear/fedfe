// Public-data interoperability benchmark. All parties run in one process.
// The ordinary GoFE DMCFE API supplies every cryptographic operation.
package main

import (
	"crypto/rand"
	"encoding/json"
	"fmt"
	"github.com/fentec-project/bn256"
	"github.com/fentec-project/gofe/data"
	"github.com/fentec-project/gofe/innerprod/fullysec"
	"math/big"
	"os"
)

type Batch struct {
	Q [][]int64
	W []int64
}
type Result struct {
	Z     []int64
	Bytes int
}

func check(err error) {
	if err != nil {
		panic(err)
	}
}
func main() {
	var b Batch
	check(json.NewDecoder(os.Stdin).Decode(&b))
	if len(b.Q) != 5 || len(b.W) != 5 || len(b.Q[0]) == 0 {
		panic("shape")
	}
	d := len(b.Q[0])
	var bound int64 = 1
	clients := make([]*fullysec.DMCFEClient, 5)
	pubs := make([]*bn256.G1, 5)
	coeff := make(data.Vector, 5)
	shares := make([]data.VectorG2, 5)
	for i, w := range b.W {
		if w < 1 || w > 1<<30 || len(b.Q[i]) != d {
			panic("invalid batch")
		}
		bound += 31 * w
		coeff[i] = big.NewInt(w)
		c, err := fullysec.NewDMCFEClient(i)
		check(err)
		clients[i] = c
		pubs[i] = c.ClientPubKey
	}
	for i, c := range clients {
		check(c.SetShare(pubs))
		s, err := c.DeriveKeyShare(coeff)
		check(err)
		shares[i] = s
	}
	var nonce [16]byte
	_, err := rand.Read(nonce[:])
	check(err)
	result := Result{make([]int64, d), 0}
	for k := 0; k < d; k++ {
		label := fmt.Sprintf("%x/%d", nonce, k)
		ct := make([]*bn256.G1, 5)
		for i, c := range clients {
			x := b.Q[i][k]
			if x < -31 || x > 31 {
				panic("unencodable input")
			}
			ct[i], err = c.Encrypt(big.NewInt(x), label)
			check(err)
			result.Bytes += len(ct[i].Marshal())
		}
		z, err := fullysec.DMCFEDecrypt(ct, shares, coeff, label, big.NewInt(bound))
		check(err)
		result.Z[k] = z.Int64()
	}
	check(json.NewEncoder(os.Stdout).Encode(result))
}
