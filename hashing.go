package nlp

import (
	"time"

	"github.com/e-gun/sparse"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/stat/distuv"
	"math/rand"
)

// SimHash implements the SimHash Locality Sensitive Hashing (LSH) algorithm for
// angular distance using sign random projections based on the work of Moses S. Charikar.
// The distance between the original vectors is preserved through the hashing process
// such that hashed vectors can be compared using Hamming Similarity for a faster,
// more space efficient, approximation of Cosine Similarity for the original vectors.
//
// Charikar, Moses S. "Similarity Estimation Techniques from Rounding Algorithms"
// in Proceedings of the thiry-fourth annual ACM symposium on Theory of computing -
// STOC '02, 2002, p. 380.
// https://www.cs.princeton.edu/courses/archive/spr04/cos598B/bib/CharikarEstim.pdf
type SimHash struct {
	hyperplanes []*mat.VecDense
	rng         *rand.Rand
}

// NewSimHash constructs a new SimHash creating a set of locality sensitive
// hash functions which are combined to accept input vectors of length dim
// and produce hashed binary vector fingerprints of length bits.  This method
// creates a series of random hyperplanes which are then compared to each
// input vector to produce the output hashed binary vector encoding the input
// vector's location in vector space relative to the hyperplanes.  Each bit in
// the output vector corresponds to the sign (1/0 for +/-) of the result of
// the dot product comparison with each random hyperplane.
func NewSimHash(bits int, dim int) *SimHash {
	return NewSimHashWithSource(bits, dim, rand.NewSource(int64(uint64(time.Now().UnixNano()))))
}

// NewSimHashWithSource is like NewSimHash but allows the caller to supply a
// seeded source for reproducible results.
func NewSimHashWithSource(bits int, dim int, src rand.Source) *SimHash {
	rng := rand.New(src)
	hyperplanes := make([]*mat.VecDense, bits)

	dist := distuv.Normal{Src: rng}

	for j := 0; j < bits; j++ {
		p := make([]float64, dim)
		for i := 0; i < dim; i++ {
			p[i] = dist.Rand()
		}
		hyperplanes[j] = mat.NewVecDense(dim, p)
	}
	return &SimHash{hyperplanes: hyperplanes, rng: rng}
}

// Hash accepts a Vector and outputs a BinaryVec (which also implements the
// Gonum Vector interface).  This method will panic if the input vector is of a
// different length than the dim parameter used when constructing the SimHash.
func (h *SimHash) Hash(v mat.Vector) *sparse.BinaryVec {
	bits := len(h.hyperplanes)
	dim := h.hyperplanes[0].Len()
	if dim != v.Len() {
		panic("The supplied vector has a different number of dimensions from the projected hyperplanes")
	}
	sig := sparse.NewBinaryVec(bits)
	for i := 0; i < bits; i++ {
		if sparse.Dot(v, h.hyperplanes[i]) >= 0 {
			sig.SetBit(i)
		}
	}
	return sig
}
