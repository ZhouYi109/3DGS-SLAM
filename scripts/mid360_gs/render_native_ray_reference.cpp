// Frozen-map ray reference. Each Gaussian contributes at its line-density peak.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {
using V3 = std::array<double, 3>;
constexpr double near_range = 0.5;
constexpr double far_range = 60.;

struct Box {
    V3 lo, hi;
};

struct Node {
    Box bounds;
    int begin, end, left = -1, right = -1;
};

struct Hit {
    double distance, opacity;
    int id;
};

bool nearer(const Hit &a, const Hit &b) {
    return a.distance < b.distance || (a.distance == b.distance && a.id < b.id);
}

struct DepthDerivative {
    int index;
    float value;
};

using DepthJacobian = std::vector<std::vector<DepthDerivative>>;

// Differentiate the clipped line peak and the peak opacity along one center direction.
std::array<double, 2> hit_direction(const double *p, const double *move,
                                    const double *ray, const Hit &hit) {
    double denominator=0., axial=0., radial=0.;
    for (int a=0; a<3; ++a) {
        double slope=0., offset=0., shift=0.;
        for (int j=0; j<3; ++j) {
            const double inverse = p[4+3*a+j];
            slope += inverse * ray[j+3];
            offset += inverse * (ray[j]-p[j]);
            shift += inverse * move[j];
        }
        denominator += slope*slope;
        axial += slope*shift;
        radial += (offset+hit.distance*slope)*shift;
    }
    const double distance_derivative = hit.distance > near_range && hit.distance < far_range
        ? axial/denominator : 0.;
    const double opacity_derivative = hit.opacity < .999 ? hit.opacity*radial : 0.;
    return {distance_derivative, opacity_derivative};
}

class Tree {
public:
    Tree(const double *parameters, const double *bounds, int n)
        : parameters_(parameters), boxes_(bounds), ids_(n) {
        nodes_.reserve(n);
        std::iota(ids_.begin(), ids_.end(), 0);
        build(0, n);
    }

    void intersect(const V3 &o, const V3 &d, std::vector<Hit> &hits, std::vector<int> &stack) const {
        hits.clear();
        visit(o, d, far_range, stack, [&](int id) { peak(o, d, id, hits); });
    }

    int candidates(const double *ray, double end, int *output, std::vector<int> &stack) const {
        const V3 o{ray[0], ray[1], ray[2]}, d{ray[3], ray[4], ray[5]};
        int count = 0;
        visit(o, d, end, stack, [&](int id) {
            const double *b = boxes_+6*id;
            if (crosses(o, d, Box{{b[0], b[1], b[2]}, {b[3], b[4], b[5]}}, end)) {
                if (output)
                    output[count] = id;
                ++count;
            }
        });
        return count;
    }

private:
    template <typename Visitor>
    void visit(const V3 &o, const V3 &d, double end, std::vector<int> &stack, Visitor visitor) const {
        stack.clear();
        stack.push_back(0);
        while (!stack.empty()) {
            const Node &node = nodes_[stack.back()];
            stack.pop_back();
            if (!crosses(o, d, node.bounds, end))
                continue;
            if (node.left >= 0) {
                stack.push_back(node.left);
                stack.push_back(node.right);
            } else {
                for (int i = node.begin; i < node.end; ++i)
                    visitor(ids_[i]);
            }
        }
    }

    const double *parameters_;
    const double *boxes_;
    std::vector<int> ids_;
    std::vector<Node> nodes_;

    int build(int start, int end) {
        const int id = static_cast<int>(nodes_.size());
        const double inf = std::numeric_limits<double>::infinity();
        Node node{Box{{inf, inf, inf}, {-inf, -inf, -inf}}, start, end};
        for (int i = start; i < end; ++i) {
            const double *box = boxes_ + 6 * ids_[i];
            for (int a = 0; a < 3; ++a) {
                node.bounds.lo[a] = std::min(node.bounds.lo[a], box[a]);
                node.bounds.hi[a] = std::max(node.bounds.hi[a], box[a+3]);
            }
        }
        nodes_.push_back(node);
        if (end-start <= 8)
            return id;
        int axis = 0;
        for (int a = 1; a < 3; ++a)
            if (node.bounds.hi[a]-node.bounds.lo[a] > node.bounds.hi[axis]-node.bounds.lo[axis])
                axis = a;
        const int middle = (start+end)/2;
        std::nth_element(ids_.begin()+start, ids_.begin()+middle, ids_.begin()+end,
                         [&](int a, int b) { return boxes_[6*a+axis]+boxes_[6*a+axis+3] <
                                                   boxes_[6*b+axis]+boxes_[6*b+axis+3]; });
        const int left = build(start, middle);
        const int right = build(middle, end);
        nodes_[id].left = left;
        nodes_[id].right = right;
        return id;
    }

    static bool crosses(const V3 &o, const V3 &d, const Box &b, double end) {
        double low = near_range, high = end;
        for (int a=0; a<3; ++a) {
            if (std::abs(d[a]) < 1e-14) {
                if (o[a] < b.lo[a] || o[a] > b.hi[a])
                    return false;
                continue;
            }
            const double first = (b.lo[a]-o[a])/d[a], last = (b.hi[a]-o[a])/d[a];
            low = std::max(low, std::min(first,last));
            high = std::min(high, std::max(first,last));
            if (low > high)
                return false;
        }
        return true;
    }

    void peak(const V3 &o, const V3 &d, int id, std::vector<Hit> &hits) const {
        const double *p = parameters_ + 13*id;
        V3 slope{}, offset{};
        for (int a=0; a<3; ++a)
            for (int j=0; j<3; ++j) {
                slope[a] += p[4+3*a+j]*d[j];
                offset[a] += p[4+3*a+j]*(o[j]-p[j]);
            }
        double den=0, dot=0;
        for (int a=0; a<3; ++a) {
            den += slope[a]*slope[a];
            dot += slope[a]*offset[a];
        }
        const double t = std::clamp(-dot/den, near_range, far_range);
        double squared=0;
        for (int a=0; a<3; ++a) {
            const double component = offset[a]+t*slope[a];
            squared += component*component;
        }
        if (squared <= 16.)
            hits.push_back(Hit{t, std::min(.999, p[3]*std::exp(-.5*squared)), id});
    }
};
} // namespace

extern "C" void render_native_rays(const double *parameters, const double *aabbs, int gaussians,
                                   const double *rays, int count, double *output) {
    Tree tree(parameters, aabbs, gaussians);
    const double missing = std::numeric_limits<double>::infinity();
    #pragma omp parallel
    {
        std::vector<Hit> hits;
        std::vector<int> stack;
        #pragma omp for schedule(dynamic, 128)
        for (int i=0; i<count; ++i) {
            const double *ray = rays+6*i;
            tree.intersect({ray[0],ray[1],ray[2]}, {ray[3],ray[4],ray[5]}, hits, stack);
            std::sort(hits.begin(), hits.end(), nearer);
            double t = 1., depth = 0., first25 = missing, first50 = missing;
            for (const auto &hit : hits) {
                const double weight = t*hit.opacity;
                depth += weight*hit.distance;
                t *= 1-hit.opacity;
                if (t <= .75 && !std::isfinite(first25))
                    first25=hit.distance;
                if (t <= .5 && !std::isfinite(first50))
                    first50=hit.distance;
                if (t < 1e-7)
                    break;
            }
            double *result = output+4*i;
            result[0]=1-t;
            result[1]=t < 1. ? depth/(1-t) : missing;
            result[2]=first25;
            result[3]=first50;
        }
    }
}

// Linearize expected depth on rays already covered by the baseline. The full
// occluding context remains in the forward and suffix passes. Sort/support
// changes contribute only to the separate finite-step replay.
extern "C" void *make_native_depth_jacobian(const double *parameters, const double *aabbs,
                                           int gaussians, const double *rays, int count,
                                           int first_edit, const double *directions,
                                           double *base, std::int64_t *offsets) {
    Tree tree(parameters, aabbs, gaussians);
    auto *jacobian = new DepthJacobian(count);
    #pragma omp parallel
    {
        std::vector<Hit> hits;
        std::vector<int> stack;
        std::vector<double> incoming;
        #pragma omp for schedule(dynamic, 128)
        for (int row=0; row<count; ++row) {
            const double *ray = rays+6*row;
            tree.intersect({ray[0],ray[1],ray[2]}, {ray[3],ray[4],ray[5]}, hits, stack);
            std::sort(hits.begin(), hits.end(), nearer);
            incoming.clear();
            double transmittance=1., moment=0.;
            for (const auto &hit : hits) {
                incoming.push_back(transmittance);
                moment += (transmittance*hit.opacity)*hit.distance;
                transmittance *= 1-hit.opacity;
                if (transmittance < 1e-7)
                    break;
            }
            const double alpha=1-transmittance;
            const double depth=alpha > 0 ? moment/alpha : std::numeric_limits<double>::infinity();
            base[2*row]=alpha;
            base[2*row+1]=depth;
            auto &entries=(*jacobian)[row];
            if (alpha >= .5) {
                double tail_alpha=0., tail_moment=0.;
                for (int layer=static_cast<int>(incoming.size())-1; layer>=0; --layer) {
                    const auto &hit=hits[layer];
                    const int edit=hit.id-first_edit;
                    if (edit >= 0) {
                        const auto change=hit_direction(parameters+13*hit.id, directions+3*edit, ray, hit);
                        const double contrast=hit.distance-depth-(tail_moment-depth*tail_alpha);
                        const double entry=incoming[layer]*(hit.opacity*change[0]+change[1]*contrast)/alpha;
                        if (std::abs(entry) > 1e-12)
                            entries.push_back({edit, static_cast<float>(entry)});
                    }
                    tail_moment=hit.opacity*hit.distance+(1-hit.opacity)*tail_moment;
                    tail_alpha=hit.opacity+(1-hit.opacity)*tail_alpha;
                }
            }
            offsets[row+1]=static_cast<std::int64_t>(entries.size());
        }
    }
    offsets[0]=0;
    std::partial_sum(offsets, offsets+count+1, offsets);
    return jacobian;
}

extern "C" void take_native_depth_jacobian(void *handle, const std::int64_t *offsets,
                                          int *indices, float *values) {
    const auto *jacobian = static_cast<const DepthJacobian *>(handle);
    #pragma omp parallel for schedule(static)
    for (std::size_t row=0; row<jacobian->size(); ++row) {
        auto destination = offsets[row];
        for (const auto &entry : (*jacobian)[row]) {
            indices[destination]=entry.index;
            values[destination]=entry.value;
            ++destination;
        }
    }
    delete jacobian;
}

extern "C" void *make_native_candidate_tree(const double *aabbs, int gaussians) {
    return new Tree(nullptr, aabbs, gaussians);
}

extern "C" void release_native_candidate_tree(void *index) {
    delete static_cast<const Tree *>(index);
}

// Reuse the same frozen tree for counting and filling every CSR batch.
extern "C" void native_ray_candidates(const void *index, const double *rays, int count,
                                      std::int64_t *offsets, int *ids) {
    const auto &tree = *static_cast<const Tree *>(index);
    #pragma omp parallel
    {
        std::vector<int> stack;
        #pragma omp for schedule(dynamic, 128)
        for (int i=0; i<count; ++i) {
            const double *ray = rays+7*i;
            if (ids)
                tree.candidates(ray, ray[6], ids+offsets[i], stack);
            else
                offsets[i+1] = tree.candidates(ray, ray[6], nullptr, stack);
        }
    }
    if (!ids) {
        offsets[0] = 0;
        std::partial_sum(offsets, offsets+count+1, offsets);
    }
}
