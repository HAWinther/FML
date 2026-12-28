#ifndef FML_FOF_DOMAIN_H
#define FML_FOF_DOMAIN_H

// =====================================================================================================================
// Friends-of-friends for particles on any box domain (Slab or Pencil): the implementation of FriendsOfFriends (FoF.h
// calls it with the default particle domain).
//
// The algorithm of FoF.h generalized from x-slabs to boxes: a task owns the box [lo, hi) (along the axes the domain
// splits over the tasks; all of the other axes). It gets a copy of the particles of the neighbor tasks within the
// buffer of its box (Slab: the 2 neighbors in x; Pencil: up to 8 in the x-y process grid, the corners included), links
// its particles and the copies on a grid covering the box with the buffer, and keeps the groups whose center it owns
// (domain.owner(center)). Groups larger than the buffer can be cut (counted in
// FoF_number_of_groups_reaching_buffer_edge, as in FoF.h). The FoF IDs of the copies go back to the tasks they came
// from.
//
// An axis with one task along it (a Slab on one task, a Pencil with P1 = 1, z) is periodic within the task: no buffer.
// =====================================================================================================================

#include <FML/FriendsOfFriends/FoF.h>
#include <FML/Global/Domain.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <utility>
#include <array>
#include <cmath>
#include <limits>
#include <vector>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#ifdef USE_OMP
#include <omp.h>
#include <parallel/algorithm>
#endif

namespace FML {
    namespace FOF {

        namespace detail {
            // The box a task owns and the process grid along each axis (axes with one task: [0,1))
            template <int NDIM>
            struct DomainBoxes {
                std::array<int, NDIM> nparts{};                // tasks along the axis (1: not split)
                std::array<std::vector<double>, NDIM> edges{}; // nparts + 1 edges
                std::array<int, NDIM> coord{};                 // the process coordinates of this task

                explicit DomainBoxes(const FML::Domain & domain) {
                    for (int d = 0; d < NDIM; d++) {
                        nparts[d] = 1;
                        edges[d] = {0.0, 1.0};
                    }
                    if (domain.is_slab()) {
                        const auto & slab = domain.get<FML::SlabDomain>();
                        nparts[0] = slab.ntasks();
                        edges[0].resize(nparts[0] + 1);
                        for (int t = 0; t < nparts[0]; t++)
                            edges[0][t] = slab.x_min(t);
                        edges[0][nparts[0]] = 1.0;
                        coord[0] = FML::ThisTask;
                    } else if (domain.holds<FML::PencilDomain>()) {
                        static_assert(NDIM >= 2, "FoF on a Pencil domain needs NDIM >= 2");
                        const auto & pencil = domain.get<FML::PencilDomain>();
                        const auto P = pencil.process_grid();
                        const auto c = pencil.coords_of(FML::ThisTask);
                        nparts[0] = P[0];
                        nparts[1] = P[1];
                        edges[0] = pencil.x_edges();
                        edges[1] = pencil.y_edges();
                        coord[0] = c[0];
                        coord[1] = c[1];
                    } else {
                        assert_mpi(false, "[FriendsOfFriends] Only Slab and Pencil domains are supported");
                    }
                }
                double lo(int d) const { return edges[d][coord[d]]; }
                double hi(int d) const { return edges[d][coord[d] + 1]; }
                bool split(int d) const { return nparts[d] > 1; }
            };
        } // namespace detail

        /// Friends-of-friends of particles on a domain (Slab or Pencil): the same arguments and results as
        /// FriendsOfFriends in FoF.h, with the domain of the particles first (e.g. MPIParticles::get_domain())
        template <class T, int NDIM, class FoFHaloClass = FoFHalo<T, NDIM>>
        void FriendsOfFriends(const FML::Domain & domain,
                              T * part,
                              size_t NumPart,
                              double linking_length,
                              int nmin_FoF_group,
                              bool periodic,
                              double Buffersize_over_Boxsize,
                              std::vector<FoFHaloClass> & LocalFoFGroups,
                              int Ngrid,
                              double mean_particle_separation) {

            // [patch] phase timers (max/mean/min over tasks printed at the end with env FML_FOF_PROFILE=1)
            std::vector<std::pair<std::string, double>> prof_t;
            auto prof_t0 = std::chrono::steady_clock::now();
            // and with it the memory: VmRSS after each phase and VmHWM (the peak since the start of FoF), MB
            const bool fof_profile = std::getenv("FML_FOF_PROFILE") and std::atoi(std::getenv("FML_FOF_PROFILE")) != 0;
            auto vm = [](const char * key) {
                std::FILE * fp = std::fopen("/proc/self/status", "r");
                char line[256];
                double v = 0.0;
                const size_t n = std::strlen(key);
                while (fp and std::fgets(line, sizeof(line), fp))
                    if (std::strncmp(line, key, n) == 0)
                        v = std::atof(line + n) / 1024.0;
                if (fp)
                    std::fclose(fp);
                return v;
            };
            std::vector<std::pair<std::string, double>> mem_t;
            if (fof_profile) {
                std::FILE * fp = std::fopen("/proc/self/clear_refs", "w"); // reset VmHWM
                if (fp) {
                    std::fputs("5", fp);
                    std::fclose(fp);
                }
                mem_t.emplace_back("mem MB: RSS at start", vm("VmRSS:"));
            }
            auto tick = [&](const char * label) {
                auto now = std::chrono::steady_clock::now();
                prof_t.emplace_back(label, std::chrono::duration<double>(now - prof_t0).count());
                prof_t0 = now;
                if (fof_profile) {
                    mem_t.emplace_back(std::string("mem MB: RSS after ") + label, vm("VmRSS:"));
                    mem_t.emplace_back(std::string("mem MB: peak by end of ") + label, vm("VmHWM:"));
                }
            };
            LocalFoFGroups.clear();
            FoF_number_of_groups_reaching_buffer_edge = 0;
            assert_mpi(domain.ntasks() == FML::NTasks, "[FriendsOfFriends] The domain is not made for NTasks tasks");
            assert_mpi(FML::PARTICLE::GetNDIM(T()) == NDIM,
                       "[FriendsOfFriends] The dimensions of particle and method do not match");
            size_t NumPart_tot = NumPart;
            FML::SumOverTasks(&NumPart_tot);
            if (NumPart_tot == 0)
                return;

            // The linking distance and the grid (as in FoF.h)
            if (not(mean_particle_separation > 0.0))
                mean_particle_separation = 1.0 / std::pow(double(NumPart_tot), 1.0 / NDIM);
            const double fof_distance = linking_length * mean_particle_separation;
            const double fof_distance2 = fof_distance * fof_distance;
            if (Ngrid <= 0)
                Ngrid = FoF_Ngrid_max;
            Ngrid = std::min(int(0.5 / fof_distance), Ngrid);
            Ngrid = std::max(1, std::min(Ngrid, int(1.0 / mean_particle_separation)));
            assert_mpi(1.0 / Ngrid > 2 * fof_distance,
                       "[FriendsOfFriends] The gridsize is too large (larger than the 2x linking distance)");

            // The boxes and the buffer
            const detail::DomainBoxes<NDIM> boxes(domain);
            const double b = Buffersize_over_Boxsize;
            for (int d = 0; d < NDIM; d++)
                if (boxes.split(d))
                    for (int t = 0; t < boxes.nparts[d]; t++)
                        assert_mpi(b <= boxes.edges[d][t + 1] - boxes.edges[d][t],
                                   "[FriendsOfFriends] The buffer is larger than a task's part of an axis: reduce the "
                                   "buffer (or the number of tasks)");
            {
                size_t noutside = 0;
#ifdef USE_OMP
#pragma omp parallel for schedule(static) reduction(+ : noutside)
#endif
                for (size_t i = 0; i < NumPart; i++) {
                    const auto * pos = FML::PARTICLE::GetPos(part[i]);
                    bool inside = true;
                    for (int d = 0; d < NDIM; d++)
                        if (boxes.split(d))
                            inside = inside and pos[d] >= boxes.lo(d) and pos[d] < boxes.hi(d);
                    noutside += inside ? 0 : 1;
                }
                assert_mpi(noutside == 0, "[FriendsOfFriends] A particle is not in the domain of the task");
            }

            // Sort the particles by y (faster linking, as in FoF.h) [patch: in parallel with OpenMP]
            auto by_y = [](const T & a, const T & c) {
                return FML::PARTICLE::GetPos(const_cast<T &>(c))[1 % NDIM] >
                       FML::PARTICLE::GetPos(const_cast<T &>(a))[1 % NDIM];
            };
#ifdef USE_OMP
            __gnu_parallel::sort(part, part + NumPart, by_y);
#else
            std::sort(part, part + NumPart, by_y);
#endif
            tick("setup: check+sort");
            double t_pack = 0.0, t_mpi = 0.0, t_unpack = 0.0;
            auto now_s = []() {
                return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
            };

            //=========================================================================
            // The buffer. One message per neighbor offset o in {-1, 0, +1}^(split axes) \ {0}: the particles within b
            // of the faces of the box on the side o (unwrapped across the periodic box to be next to the box of the
            // neighbor), to the task at coord + o, while receiving from the task at coord - o
            //=========================================================================
            std::vector<int> split_axes;
            for (int d = 0; d < NDIM; d++)
                if (boxes.split(d))
                    split_axes.push_back(d);
            std::vector<std::array<int, NDIM>> offsets;
            {
                const int nsplit = int(split_axes.size());
                int ncomb = 1;
                for (int k = 0; k < nsplit; k++)
                    ncomb *= 3;
                for (int c = 0; c < ncomb; c++) {
                    std::array<int, NDIM> o{};
                    bool zero = true;
                    for (int k = 0, n = c; k < nsplit; k++, n /= 3) {
                        o[split_axes[k]] = n % 3 - 1;
                        zero = zero and o[split_axes[k]] == 0;
                    }
                    if (not zero)
                        offsets.push_back(o);
                }
            }
            auto rank_of = [&](std::array<int, NDIM> c) {
                if (domain.is_slab())
                    return ((c[0] % boxes.nparts[0]) + boxes.nparts[0]) % boxes.nparts[0];
                return domain.get<FML::PencilDomain>().rank_of(c[0], c[1]);
            };
            // Is the particle sent along the offset (and the shift of its position for the neighbor)? Non-periodic:
            // not across the edge of the box
            auto sent_along = [&](const T & p, const std::array<int, NDIM> & o, std::array<double, NDIM> & shift) {
                const auto * pos = FML::PARTICLE::GetPos(const_cast<T &>(p));
                for (int d = 0; d < NDIM; d++) {
                    shift[d] = 0.0;
                    if (o[d] == 0)
                        continue;
                    const bool near = o[d] < 0 ? pos[d] < boxes.lo(d) + b : pos[d] >= boxes.hi(d) - b;
                    if (not near)
                        return false;
                    const bool wraps =
                        (o[d] < 0 and boxes.coord[d] == 0) or (o[d] > 0 and boxes.coord[d] == boxes.nparts[d] - 1);
                    if (wraps and not periodic)
                        return false;
                    if (wraps)
                        shift[d] = o[d] < 0 ? 1.0 : -1.0;
                }
                return true;
            };

            const size_t bytes_per_particle = NumPart > 0 ? size_t(FML::PARTICLE::GetSize(part[0])) : 0;
            FML::COMMUNICATION::Count record_bytes = bytes_per_particle;
            const auto record_sizes = FML::GatherFromTasks(&record_bytes);
            const size_t common_bytes = size_t(*std::max_element(record_sizes.begin(), record_sizes.end()));

            std::vector<T> boundary_particles;
            std::vector<size_t> nsend(offsets.size(), 0), nrecv(offsets.size(), 0), recv_start(offsets.size(), 0);
            std::vector<std::array<int, NDIM>> neighbor_send(offsets.size()), neighbor_recv(offsets.size());
            for (size_t m = 0; m < offsets.size(); m++) {
                std::array<int, NDIM> to = boxes.coord, from = boxes.coord;
                for (int d = 0; d < NDIM; d++) {
                    to[d] += offsets[m][d];
                    from[d] -= offsets[m][d];
                }
                neighbor_send[m] = to;
                neighbor_recv[m] = from;
            }
#ifdef USE_MPI
            {
                // [patch] Memory: the counts first, the copies allocated once, and the particles sent in pieces of
                // at most ~256 MB. (Before: a send and a receive buffer of a whole message plus the copies growing
                // by reallocation, 2-3x the copies on top of them: the peak memory of the whole simulation.)
                // Threaded packing/unpacking, in the serial order
                FML::COMMUNICATION::require_count(NumPart < size_t(std::numeric_limits<uint32_t>::max()),
                                                  "[FoF] too many particles on a task for 32-bit indices");
                double ts = now_s();
                auto send_list = [&](size_t m, std::vector<uint32_t> * idx) {
                    int maxthreads = 1;
#ifdef USE_OMP
                    maxthreads = omp_get_max_threads();
#endif
                    std::vector<size_t> tstart(maxthreads + 1, 0);
#ifdef USE_OMP
#pragma omp parallel
#endif
                    {
                        int t = 0, nt = 1;
#ifdef USE_OMP
                        t = omp_get_thread_num();
                        nt = omp_get_num_threads();
#endif
                        const size_t i0 = NumPart * t / nt, i1 = NumPart * (t + 1) / nt;
                        std::array<double, NDIM> sh;
                        size_t cnt = 0;
                        for (size_t i = i0; i < i1; i++)
                            if (sent_along(part[i], offsets[m], sh))
                                cnt++;
                        tstart[t + 1] = cnt;
#ifdef USE_OMP
#pragma omp barrier
#pragma omp single
#endif
                        {
                            for (int k = 0; k < nt; k++)
                                tstart[k + 1] += tstart[k];
                            if (idx)
                                idx->resize(tstart[nt]);
                        }
                        if (idx) {
                            size_t k = tstart[t];
                            for (size_t i = i0; i < i1; i++)
                                if (sent_along(part[i], offsets[m], sh))
                                    (*idx)[k++] = uint32_t(i);
                        }
                    }
                    return tstart.back() > 0 ? tstart[tstart.size() - 1] : size_t(0);
                };
                // The counts
                size_t nrecv_total = 0;
                for (size_t m = 0; m < offsets.size(); m++) {
                    nsend[m] = 0;
                    {
                        std::vector<uint32_t> idx;
                        send_list(m, &idx);
                        nsend[m] = idx.size();
                    }
                    unsigned long long ns = nsend[m], nr = 0;
                    MPI_Sendrecv(&ns,
                                 1,
                                 MPI_UNSIGNED_LONG_LONG,
                                 rank_of(neighbor_send[m]),
                                 10,
                                 &nr,
                                 1,
                                 MPI_UNSIGNED_LONG_LONG,
                                 rank_of(neighbor_recv[m]),
                                 10,
                                 FML::communicator,
                                 MPI_STATUS_IGNORE);
                    nrecv[m] = size_t(nr);
                    recv_start[m] = nrecv_total;
                    nrecv_total += nrecv[m];
                }
                boundary_particles.resize(nrecv_total);
                t_pack += now_s() - ts;
                // The particles, in pieces (the same number of pieces on all tasks)
                const size_t piece = std::max(size_t(1), (size_t(256) << 20) / std::max(common_bytes, size_t(1)));
                MPI_Datatype rec_type;
                MPI_Type_contiguous(int(common_bytes), MPI_BYTE, &rec_type);
                MPI_Type_commit(&rec_type);
                std::vector<char> sendbuf, recvbuf;
                for (size_t m = 0; m < offsets.size(); m++) {
                    ts = now_s();
                    std::vector<uint32_t> idx;
                    send_list(m, &idx);
                    long long npieces = (long long)((std::max(nsend[m], nrecv[m]) + piece - 1) / piece);
                    FML::MaxOverTasks(&npieces);
                    sendbuf.resize(std::min(nsend[m], piece) * common_bytes);
                    recvbuf.resize(std::min(nrecv[m], piece) * common_bytes);
                    t_pack += now_s() - ts;
                    for (long long pc = 0; pc < npieces; pc++) {
                        ts = now_s();
                        const size_t s0 = std::min(nsend[m], size_t(pc) * piece), s1 = std::min(nsend[m], s0 + piece);
                        const size_t r0 = std::min(nrecv[m], size_t(pc) * piece), r1 = std::min(nrecv[m], r0 + piece);
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
                        for (size_t j = s0; j < s1; j++) {
                            std::array<double, NDIM> sh{};
                            T copy = part[idx[j]];
                            sent_along(copy, offsets[m], sh);
                            auto * pos = FML::PARTICLE::GetPos(copy);
                            for (int d = 0; d < NDIM; d++)
                                pos[d] += sh[d];
                            FML::PARTICLE::AppendToBuffer(copy, sendbuf.data() + (j - s0) * common_bytes);
                        }
                        t_pack += now_s() - ts;
                        ts = now_s();
                        MPI_Sendrecv(sendbuf.data(),
                                     int(s1 - s0),
                                     rec_type,
                                     rank_of(neighbor_send[m]),
                                     11,
                                     recvbuf.data(),
                                     int(r1 - r0),
                                     rec_type,
                                     rank_of(neighbor_recv[m]),
                                     11,
                                     FML::communicator,
                                     MPI_STATUS_IGNORE);
                        t_mpi += now_s() - ts;
                        ts = now_s();
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
                        for (size_t j = r0; j < r1; j++)
                            FML::PARTICLE::AssignFromBuffer(boundary_particles[recv_start[m] + j],
                                                            recvbuf.data() + (j - r0) * common_bytes);
                        t_unpack += now_s() - ts;
                    }
                }
                MPI_Type_free(&rec_type);
            }
#endif
            prof_t.emplace_back("setup: pack", t_pack);
            prof_t.emplace_back("setup: MPI sendrecv", t_mpi);
            prof_t.emplace_back("setup: resize+unpack", t_unpack);
            const size_t NumPart_boundary = boundary_particles.size();
            const size_t NumPart_total = NumPart + NumPart_boundary;
            tick("setup+boundary exchange");

            //=========================================================================
            // The grid over the box and the buffer (split axes: from lo - b, not periodic; the others: periodic)
            //=========================================================================
            std::array<double, NDIM> origin{};
            std::array<int, NDIM> ncells{};
            for (int d = 0; d < NDIM; d++) {
                origin[d] = boxes.split(d) ? boxes.lo(d) - b : 0.0;
                ncells[d] = boxes.split(d) ? int(std::ceil((boxes.hi(d) - boxes.lo(d) + 2 * b) * Ngrid)) : Ngrid;
            }
            size_t ncells_total = 1;
            for (int d = 0; d < NDIM; d++)
                ncells_total *= size_t(ncells[d]);
            if (FoF_verbose) {
                long long nboundary = (long long)NumPart_boundary;
                FML::SumOverTasks(&nboundary);
                if (FML::ThisTask == 0) {
                    std::cout << "\n#=====================================================\n";
                    std::cout << "# FriendsOfFriends linking (" << domain.type_name() << " domain)\n";
                    std::cout << "# FoF Linking Length: " << linking_length << "\n";
                    std::cout << "# FoF Linking Distance: " << fof_distance << "\n";
                    std::cout << "# Buffer / Boxsize: " << Buffersize_over_Boxsize << "\n";
                    std::cout << "# Periodic box: " << std::boolalpha << periodic << "\n";
                    std::cout << "# FoF linking Gridsize = " << Ngrid << " (cells on task 0: " << ncells_total << ")\n";
                    std::cout << "# Maximum possible FoF gridsize = " << int(0.5 / fof_distance) << "\n";
                    std::cout << "# Boundary particles copied (all tasks): " << nboundary << "\n";
                    std::cout << "#=====================================================\n\n";
                }
            }
            auto particle = [&](size_t g) -> T & {
                return g < NumPart_boundary ? boundary_particles[g] : part[g - NumPart_boundary];
            };
            auto cell_coord = [&](const T & p, std::array<int, NDIM> & c, std::array<int, NDIM> * side) {
                const auto * pos = FML::PARTICLE::GetPos(const_cast<T &>(p));
                size_t index = 0;
                for (int d = 0; d < NDIM; d++) {
                    const double x = (pos[d] - origin[d]) * Ngrid;
                    c[d] = std::clamp(int(x), 0, ncells[d] - 1);
                    if (side)
                        (*side)[d] = (x - c[d] > 0.5) ? +1 : -1;
                    index = index * ncells[d] + c[d];
                }
                return index;
            };
            // Counting sort of the particles (boundary first, as in FoF.h) into the cells
            // [patch] 32-bit indices (memory)
            FML::COMMUNICATION::require_count(NumPart_total < size_t(std::numeric_limits<uint32_t>::max()),
                                              "[FoF] too many particles (with the copies) on a task for 32-bit indices");
            const uint32_t nofid = std::numeric_limits<uint32_t>::max();
            std::vector<uint32_t> cell_start(ncells_total + 1, 0), cell_count(ncells_total, 0),
                cell_particles(NumPart_total);
            if (ncells_total < size_t(std::numeric_limits<uint32_t>::max())) {
                // [patch] the cell indices computed in parallel (the counting sort itself serial: same order)
                std::vector<uint32_t> cellof(NumPart_total);
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
                for (size_t g = 0; g < NumPart_total; g++) {
                    std::array<int, NDIM> c;
                    cellof[g] = uint32_t(cell_coord(particle(g), c, nullptr));
                }
                for (size_t g = 0; g < NumPart_total; g++)
                    cell_start[cellof[g] + 1]++;
                for (size_t k = 0; k < ncells_total; k++)
                    cell_start[k + 1] += cell_start[k];
                std::vector<uint32_t> next(cell_start.begin(), cell_start.end() - 1);
                for (size_t g = 0; g < NumPart_total; g++)
                    cell_particles[next[cellof[g]]++] = g;
                for (size_t k = 0; k < ncells_total; k++)
                    cell_count[k] = cell_start[k + 1] - cell_start[k];
            } else {
                std::array<int, NDIM> c;
                for (size_t g = 0; g < NumPart_total; g++)
                    cell_start[cell_coord(particle(g), c, nullptr) + 1]++;
                for (size_t k = 0; k < ncells_total; k++)
                    cell_start[k + 1] += cell_start[k];
                std::vector<uint32_t> next(cell_start.begin(), cell_start.end() - 1);
                for (size_t g = 0; g < NumPart_total; g++)
                    cell_particles[next[cell_coord(particle(g), c, nullptr)]++] = g;
                for (size_t k = 0; k < ncells_total; k++)
                    cell_count[k] = cell_start[k + 1] - cell_start[k];
            }

            tick("cell sort");
            //=========================================================================
            // The linking. Serial (as in FoF.h: only the 2^NDIM cells on the particle's side; linked particles are
            // removed from their cells) or with OpenMP threads [patch]: the cells are cut into chunks along one axis,
            // each chunk is linked on its own (the same flood fill, restricted to the chunk's cells: no races), the
            // groups are joined across the chunk faces with a union-find, and the groups are numbered by their lowest
            // particle index as in the serial loop. The groups and their IDs are the same as serial; the halo sums
            // are done in increasing particle index instead of the order of the flood fill (round-off).
            // Env: FML_FOF_SERIAL=1 the serial code; FML_FOF_CHECK=1 both, and compare.
            //=========================================================================
            // Is a particle within a linking length of the outer edge of the buffer (its group might continue)?
            auto reaches_edge = [&](const T & p) {
                const auto * pos = FML::PARTICLE::GetPos(const_cast<T &>(p));
                for (int d = 0; d < NDIM; d++)
                    if (boxes.split(d) and
                        (pos[d] < boxes.lo(d) - b + fof_distance or pos[d] > boxes.hi(d) + b - fof_distance))
                        return true;
                return false;
            };
            // Friends of g among the active particles of the 2^NDIM cells on its side, restricted (ca >= 0) to the
            // cells with coordinate in [clo, chi) along the axis ca. The friends get the ID id and go on the stack
            auto find_friends = [&](std::vector<uint32_t> & fid,
                                    size_t g,
                                    size_t id,
                                    int ca,
                                    int clo,
                                    int chi,
                                    std::vector<size_t> & stack) {
                const auto * pos1 = FML::PARTICLE::GetPos(particle(g));
                std::array<int, NDIM> c, side, nb;
                cell_coord(particle(g), c, &side);
                for (int nbcell = 0; nbcell < FML::power(2, NDIM); nbcell++) {
                    bool skip = false;
                    size_t index = 0;
                    for (int d = 0, n = 1; d < NDIM; d++, n *= 2) {
                        nb[d] = c[d] + (nbcell / n % 2) * side[d];
                        if (nb[d] < 0 or nb[d] >= ncells[d]) {
                            if (boxes.split(d) or not periodic) {
                                skip = true;
                                break;
                            }
                            nb[d] = (nb[d] + ncells[d]) % ncells[d];
                        }
                        if (d == ca and (nb[d] < clo or nb[d] >= chi)) {
                            skip = true;
                            break;
                        }
                        index = index * ncells[d] + nb[d];
                    }
                    if (skip)
                        continue;
                    uint32_t * list = cell_particles.data() + cell_start[index];
                    uint32_t & n_active = cell_count[index];
                    for (size_t ii = 0; ii < n_active;) {
                        const size_t h = list[ii];
                        if (fid[h] != nofid) {
                            std::swap(list[ii], list[n_active - 1]);
                            n_active--;
                            continue;
                        }
                        ii++;
                        if (h == g)
                            continue;
                        const auto * pos2 = FML::PARTICLE::GetPos(particle(h));
                        double dist2 = 0.0;
                        for (int d = 0; d < NDIM; d++) {
                            double dx = std::abs(pos2[d] - pos1[d]);
                            if (dx > 0.5 and periodic)
                                dx -= 1.0;
                            dist2 += dx * dx;
                        }
                        if (dist2 < fof_distance2) {
                            fid[h] = uint32_t(id);
                            if (fid[g] == nofid)
                                fid[g] = uint32_t(id);
                            stack.push_back(h);
                        }
                    }
                }
            };
            // Kept by the task that owns its center?
            auto owned = [&](FoFHaloClass & halo) {
                std::array<double, NDIM> center;
                const auto * hp = halo.get_pos();
                for (int d = 0; d < NDIM; d++) {
                    center[d] = hp[d];
                    if (periodic)
                        center[d] -= std::floor(center[d]);
                    if (center[d] >= 1.0)
                        center[d] = 0.0;
                }
                return domain.owner(center.data()) == FML::ThisTask;
            };
            auto reset_cells = [&]() {
                for (size_t k = 0; k < ncells_total; k++)
                    cell_count[k] = cell_start[k + 1] - cell_start[k];
            };

            // The serial linking (unchanged)
            auto link_serial = [&](std::vector<uint32_t> & fid,
                                   std::vector<FoFHaloClass> & groups,
                                   std::vector<char> & kept_group,
                                   size_t & nid,
                                   size_t & nedge) {
                std::vector<size_t> stack;
                nid = 0;
                nedge = 0;
                for (size_t g = 0; g < NumPart_total; g++) {
                    if (fid[g] != nofid)
                        continue;
                    stack.clear();
                    find_friends(fid, g, nid, -1, 0, 0, stack);
                    if (stack.empty())
                        continue;
                    FoFHaloClass halo(nid);
                    halo.add(particle(g), periodic);
                    bool edge = reaches_edge(particle(g));
                    while (not stack.empty()) {
                        const size_t h = stack.back();
                        stack.pop_back();
                        halo.add(particle(h), periodic);
                        edge = edge or reaches_edge(particle(h));
                        find_friends(fid, h, nid, -1, 0, 0, stack);
                    }
                    bool kept = false;
                    if (int(halo.np) >= nmin_FoF_group and owned(halo)) {
                        groups.push_back(halo);
                        kept = true;
                        if (edge)
                            nedge++;
                    }
                    kept_group.push_back(kept ? 1 : 0);
                    nid++;
                }
            };

            // The threaded linking
            std::vector<std::pair<std::string, double>> omp_prof;
            auto link_parallel = [&](std::vector<uint32_t> & fid,
                                     std::vector<FoFHaloClass> & groups,
                                     std::vector<char> & kept_group,
                                     size_t & nid,
                                     size_t & nedge) {
                auto t0 = std::chrono::steady_clock::now();
                auto lap = [&](const char * label) {
                    auto now = std::chrono::steady_clock::now();
                    omp_prof.emplace_back(label, std::chrono::duration<double>(now - t0).count());
                    t0 = now;
                };
                int nthreads = 1;
#ifdef USE_OMP
                nthreads = omp_get_max_threads();
#endif
                // The chunk axis: the one with the most cells (y on ties)
                int ca = 1 % NDIM;
                for (int d = 0; d < NDIM; d++)
                    if (ncells[d] > ncells[ca])
                        ca = d;
                const bool ca_wraps = periodic and not boxes.split(ca);
                const int nchunks = nthreads == 1 ? 1 : std::max(1, std::min(ncells[ca] / 4, 8 * nthreads));
                std::vector<int> chunk_lo(nchunks + 1);
                for (int c = 0; c <= nchunks; c++)
                    chunk_lo[c] = int((long long)(ncells[ca]) * c / nchunks);
                size_t stride = 1, nouter = 1;
                for (int d = ca + 1; d < NDIM; d++)
                    stride *= size_t(ncells[d]);
                for (int d = 0; d < ca; d++)
                    nouter *= size_t(ncells[d]);

                // (1) Each chunk on its own; label: the lowest particle index of the group within the chunk
#ifdef USE_OMP
#pragma omp parallel
#endif
                {
                    std::vector<size_t> stack, plist;
#ifdef USE_OMP
#pragma omp for schedule(dynamic, 1)
#endif
                    for (int c = 0; c < nchunks; c++) {
                        plist.clear();
                        for (size_t o = 0; o < nouter; o++)
                            for (int cc = chunk_lo[c]; cc < chunk_lo[c + 1]; cc++) {
                                const size_t k0 = (o * ncells[ca] + cc) * stride;
                                plist.insert(plist.end(),
                                             cell_particles.begin() + cell_start[k0],
                                             cell_particles.begin() + cell_start[k0 + stride]);
                            }
                        std::sort(plist.begin(), plist.end());
                        for (const size_t g : plist) {
                            if (fid[g] != nofid)
                                continue;
                            stack.clear();
                            find_friends(fid, g, g, ca, chunk_lo[c], chunk_lo[c + 1], stack);
                            while (not stack.empty()) {
                                const size_t h = stack.back();
                                stack.pop_back();
                                find_friends(fid, h, g, ca, chunk_lo[c], chunk_lo[c + 1], stack);
                            }
                        }
                    }
                }
                lap("omp: chunks");
                auto label = [&](size_t g) { return fid[g] == nofid ? g : size_t(fid[g]); };

                // (2) Join across the chunk faces: the particles of the last cell layer of a chunk (within a linking
                // distance of the face) with the 3^(NDIM-1) cells next to them in the first layer of the next chunk.
                // Union-find over the labels, the root being the lowest index
                using UF = std::unordered_map<size_t, size_t>;
                auto uf_find = [](UF & uf, size_t x) {
                    size_t r = x;
                    for (auto it = uf.find(r); it != uf.end() and it->second != r; it = uf.find(r))
                        r = it->second;
                    while (x != r) {
                        auto it = uf.find(x);
                        const size_t next = it->second;
                        it->second = r;
                        x = next;
                    }
                    return r;
                };
                auto uf_unite = [&](UF & uf, size_t a, size_t c) {
                    const size_t ra = uf_find(uf, a), rc = uf_find(uf, c);
                    if (ra == rc)
                        return;
                    if (ra < rc)
                        uf[rc] = ra;
                    else
                        uf[ra] = rc;
                };
                const int nfaces = nchunks == 1 ? 0 : (ca_wraps ? nchunks : nchunks - 1);
                std::vector<std::vector<std::pair<size_t, size_t>>> joins(nthreads);
                int nother = 1;
                for (int d = 0; d < NDIM - 1; d++)
                    nother *= 3;
#ifdef USE_OMP
#pragma omp parallel
#endif
                {
                    int t = 0;
#ifdef USE_OMP
                    t = omp_get_thread_num();
#endif
                    UF uf;
#ifdef USE_OMP
#pragma omp for schedule(dynamic, 1)
#endif
                    for (int f = 0; f < nfaces; f++) {
                        size_t last_lp = no_FoF_ID, last_lq = no_FoF_ID;
                        const int L = chunk_lo[f + 1] - 1, U = chunk_lo[f + 1] % ncells[ca];
                        for (size_t o = 0; o < nouter; o++)
                            for (size_t in = 0; in < stride; in++) {
                                const size_t k = (o * ncells[ca] + L) * stride + in;
                                std::array<int, NDIM> c;
                                for (size_t kk = k, d = NDIM; d-- > 0;) {
                                    c[d] = int(kk % ncells[d]);
                                    kk /= ncells[d];
                                }
                                for (size_t ip = cell_start[k]; ip < cell_start[k + 1]; ip++) {
                                    const size_t p = cell_particles[ip];
                                    const auto * pos1 = FML::PARTICLE::GetPos(particle(p));
                                    if ((pos1[ca] - origin[ca]) * Ngrid - L < 1.0 - fof_distance * Ngrid)
                                        continue;
                                    const size_t lp = label(p);
                                    for (int m = 0; m < nother; m++) {
                                        std::array<int, NDIM> nb;
                                        bool skip = false;
                                        size_t index = 0;
                                        for (int d = 0, n = m; d < NDIM; d++) {
                                            if (d == ca) {
                                                nb[d] = U;
                                            } else {
                                                nb[d] = c[d] + n % 3 - 1;
                                                n /= 3;
                                                if (nb[d] < 0 or nb[d] >= ncells[d]) {
                                                    if (boxes.split(d) or not periodic) {
                                                        skip = true;
                                                        break;
                                                    }
                                                    nb[d] = (nb[d] + ncells[d]) % ncells[d];
                                                }
                                            }
                                            index = index * ncells[d] + nb[d];
                                        }
                                        if (skip)
                                            continue;
                                        for (size_t iq = cell_start[index]; iq < cell_start[index + 1]; iq++) {
                                            const size_t q = cell_particles[iq];
                                            const size_t lq = label(q);
                                            if (lq == last_lq and lp == last_lp)
                                                continue; // already joined (most pairs in a big group)
                                            const auto * pos2 = FML::PARTICLE::GetPos(particle(q));
                                            double dist2 = 0.0;
                                            for (int d = 0; d < NDIM; d++) {
                                                double dx = std::abs(pos2[d] - pos1[d]);
                                                if (dx > 0.5 and periodic)
                                                    dx -= 1.0;
                                                dist2 += dx * dx;
                                            }
                                            if (dist2 < fof_distance2) {
                                                uf_unite(uf, lp, lq);
                                                last_lp = lp;
                                                last_lq = lq;
                                            }
                                        }
                                    }
                                }
                            }
                    }
                    for (auto & kv : uf)
                        joins[t].emplace_back(kv.first, uf_find(uf, kv.first));
                }
                UF root;
                for (auto & jt : joins)
                    for (auto & [a, r] : jt)
                        if (a != r)
                            uf_unite(root, a, r);
                for (auto & kv : root)
                    kv.second = uf_find(root, kv.first);
                lap("omp: join faces");

                // (3) The groups: fid = the lowest index of the group; numbered by it (as the serial loop), singles
                // none
                std::vector<char> multi(NumPart_total, 0);
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
                for (size_t g = 0; g < NumPart_total; g++) {
                    const size_t l = label(g);
                    const auto it = root.find(l);
                    const size_t r = it == root.end() ? l : it->second;
                    fid[g] = uint32_t(r);
                    if (r != g) {
#ifdef USE_OMP
#pragma omp atomic write
#endif
                        multi[r] = 1;
                    }
                }
                std::vector<uint32_t> & gidmap = cell_particles; // not needed any more
                nid = 0;
                for (size_t g = 0; g < NumPart_total; g++)
                    if (multi[g])
                        gidmap[g] = uint32_t(nid++);
#ifdef USE_OMP
#pragma omp parallel for schedule(static)
#endif
                for (size_t g = 0; g < NumPart_total; g++)
                    fid[g] = multi[fid[g]] ? gidmap[fid[g]] : nofid;
                std::vector<char>().swap(multi);
                // The members of each group, in increasing index
                std::vector<size_t> gstart(nid + 1, 0);
                for (size_t g = 0; g < NumPart_total; g++)
                    if (fid[g] != nofid)
                        gstart[fid[g] + 1]++;
                for (size_t i = 0; i < nid; i++)
                    gstart[i + 1] += gstart[i];
                std::vector<uint32_t> & members = cell_particles;
                {
                    std::vector<size_t> next(gstart.begin(), gstart.end() - 1);
                    for (size_t g = 0; g < NumPart_total; g++)
                        if (fid[g] != nofid)
                            members[next[fid[g]]++] = uint32_t(g);
                }
                lap("omp: number groups");
                // (4) The halos with at least nmin particles
                std::vector<size_t> big;
                for (size_t i = 0; i < nid; i++)
                    if (gstart[i + 1] - gstart[i] >= size_t(std::max(nmin_FoF_group, 1)))
                        big.push_back(i);
                std::vector<FoFHaloClass> halos;
                halos.reserve(big.size());
                for (const size_t i : big)
                    halos.emplace_back(i);
                std::vector<char> edge(big.size(), 0);
#ifdef USE_OMP
#pragma omp parallel for schedule(dynamic, 64)
#endif
                for (size_t j = 0; j < big.size(); j++) {
                    bool e = false;
                    for (size_t ii = gstart[big[j]]; ii < gstart[big[j] + 1]; ii++) {
                        halos[j].add(particle(members[ii]), periodic);
                        e = e or reaches_edge(particle(members[ii]));
                    }
                    edge[j] = e ? 1 : 0;
                }
                kept_group.assign(nid, 0);
                nedge = 0;
                for (size_t j = 0; j < big.size(); j++)
                    if (owned(halos[j])) {
                        groups.push_back(halos[j]);
                        kept_group[big[j]] = 1;
                        if (edge[j])
                            nedge++;
                    }
                lap("omp: halos");
            };

            const char * env_serial = std::getenv("FML_FOF_SERIAL");
            const char * env_check = std::getenv("FML_FOF_CHECK");
            const bool fof_serial = env_serial and std::atoi(env_serial) != 0;
            const bool fof_check = env_check and std::atoi(env_check) != 0;
            std::vector<uint32_t> fofid(NumPart_total, nofid);
            std::vector<char> kept_group;
            size_t FoFID = 0, nedge = 0;
            if (fof_serial) {
                link_serial(fofid, LocalFoFGroups, kept_group, FoFID, nedge);
            } else if (fof_check) {
                std::vector<uint32_t> fofid_s(NumPart_total, nofid);
                std::vector<char> kept_s;
                std::vector<FoFHaloClass> groups_s;
                size_t nid_s = 0, nedge_s = 0;
                link_serial(fofid_s, groups_s, kept_s, nid_s, nedge_s);
                tick("serial linking (check)");
                reset_cells();
                link_parallel(fofid, LocalFoFGroups, kept_group, FoFID, nedge);
                // Compare
                long long bad_fid = 0, bad_halo = 0;
                double dpos = 0.0, dvel = 0.0, dsig = 0.0;
                for (size_t g = 0; g < NumPart_total; g++)
                    bad_fid += fofid[g] != fofid_s[g];
                bad_halo += (FoFID != nid_s) + (nedge != nedge_s) + (kept_group != kept_s);
                if (LocalFoFGroups.size() != groups_s.size())
                    bad_halo += 1000000;
                else
                    for (size_t i = 0; i < groups_s.size(); i++) {
                        auto & h1 = LocalFoFGroups[i];
                        auto & h2 = groups_s[i];
                        bad_halo += (h1.id != h2.id) + (h1.np != h2.np);
                        for (int d = 0; d < NDIM; d++) {
                            double dx = std::abs(h1.pos[d] - h2.pos[d]);
                            dx = std::min(dx, 1.0 - dx);
                            dpos = std::max(dpos, dx);
                            dvel = std::max(dvel, std::abs(h1.vel[d] - h2.vel[d]) / (std::abs(h2.vel[d]) + 1e-30));
                            dsig = std::max(dsig,
                                            std::abs(h1.vel_rms[d] - h2.vel_rms[d]) / (std::abs(h2.vel_rms[d]) + 1e-30));
                        }
                    }
                long long ng = (long long)groups_s.size();
                FML::SumOverTasks(&bad_fid);
                FML::SumOverTasks(&bad_halo);
                FML::SumOverTasks(&ng);
                FML::MaxOverTasks(&dpos);
                FML::MaxOverTasks(&dvel);
                FML::MaxOverTasks(&dsig);
                if (FML::ThisTask == 0)
                    std::cout << "# [FoF check] threaded vs serial: " << ng << " halos; particle FoF IDs differing: "
                              << bad_fid << "; halo id/np/count mismatches: " << bad_halo
                              << "; max |dpos| (box units) " << dpos << ", max rel dvel " << dvel
                              << ", max rel d<v^2> " << dsig << "\n";
            } else {
                link_parallel(fofid, LocalFoFGroups, kept_group, FoFID, nedge);
            }
            for (auto & [label, t] : omp_prof)
                prof_t.emplace_back(label, t);
            FoF_number_of_groups_reaching_buffer_edge = nedge;
            tick("linking+halo accumulation");
            FML::SumOverTasks(&FoF_number_of_groups_reaching_buffer_edge);
            if (FoF_number_of_groups_reaching_buffer_edge > 0 and FML::ThisTask == 0)
                std::cout << "WARNING: [FriendsOfFriends] " << FoF_number_of_groups_reaching_buffer_edge
                          << " groups reach the edge of the buffer of particles copied from the neighbor tasks ("
                          << Buffersize_over_Boxsize << " of the box). They might be cut off and then also found as "
                          << "a second, partial group on the neighbor task. Increase the buffer (to more than the size "
                          << "of the largest groups) to be sure the result does not depend on the number of tasks\n";

            // Unique IDs over the tasks
            std::vector<long long int> addfofid(FML::NTasks, 0);
            for (int i = FML::ThisTask + 1; i < FML::NTasks; i++)
                addfofid[i] = (long long int)FoFID;
            FML::SumArrayOverTasks(addfofid.data(), addfofid.size());
            const size_t add = size_t(addfofid[FML::ThisTask]);
            for (auto & h : LocalFoFGroups) {
                h.id += add;
                h.finalize(periodic);
            }

            // The FoF IDs in the particles (the copies' IDs back to the tasks they came from, in the same order)
            if constexpr (FML::PARTICLE::has_set_fofid<T>()) {
                auto global_id = [&](uint32_t localid) {
                    return (localid != nofid and kept_group[localid]) ? size_t(localid) + add : no_FoF_ID;
                };
                for (size_t i = 0; i < NumPart; i++)
                    FML::PARTICLE::SetFoFID(part[i], global_id(fofid[NumPart_boundary + i]));
#ifdef USE_MPI
                for (size_t m = 0; m < offsets.size(); m++) {
                    std::vector<size_t> back(nrecv[m]), mine(nsend[m]);
                    for (size_t i = 0; i < nrecv[m]; i++)
                        back[i] = global_id(fofid[recv_start[m] + i]);
                    // Same here: count in size_t's, not bytes
                    MPI_Datatype id_type;
                    MPI_Type_contiguous(int(sizeof(size_t)), MPI_BYTE, &id_type);
                    MPI_Type_commit(&id_type);
                    FML::COMMUNICATION::require_count(nsend[m] <= size_t(INT_MAX) and nrecv[m] <= size_t(INT_MAX),
                                                      "[FoF] too many boundary particles for one message");
                    MPI_Sendrecv(back.data(),
                                 int(nrecv[m]),
                                 id_type,
                                 rank_of(neighbor_recv[m]),
                                 12,
                                 mine.data(),
                                 int(nsend[m]),
                                 id_type,
                                 rank_of(neighbor_send[m]),
                                 12,
                                 FML::communicator,
                                 MPI_STATUS_IGNORE);
                    MPI_Type_free(&id_type);
                    // [patch] threaded: each thread a contiguous range, its first record from a count
                    int maxthreads = 1;
#ifdef USE_OMP
                    maxthreads = omp_get_max_threads();
#endif
                    std::vector<size_t> tstart(maxthreads + 1, 0);
#ifdef USE_OMP
#pragma omp parallel
#endif
                    {
                        int t = 0, nt = 1;
#ifdef USE_OMP
                        t = omp_get_thread_num();
                        nt = omp_get_num_threads();
#endif
                        const size_t i0 = NumPart * t / nt, i1 = NumPart * (t + 1) / nt;
                        std::array<double, NDIM> sh;
                        size_t cnt = 0;
                        for (size_t i = i0; i < i1; i++)
                            if (sent_along(part[i], offsets[m], sh))
                                cnt++;
                        tstart[t + 1] = cnt;
#ifdef USE_OMP
#pragma omp barrier
#pragma omp single
#endif
                        for (int kk = 0; kk < nt; kk++)
                            tstart[kk + 1] += tstart[kk];
                        size_t k = tstart[t];
                        for (size_t i = i0; i < i1; i++)
                            if (sent_along(part[i], offsets[m], sh)) {
                                if (mine[k] != no_FoF_ID)
                                    FML::PARTICLE::SetFoFID(part[i], mine[k]);
                                k++;
                            }
                    }
                }
#endif
            }

            tick("ids+finalize+id exchange");
            for (auto & x : mem_t)
                prof_t.push_back(x);
            if (fof_profile) for (auto & [label, t] : prof_t) {
                double tmax = t, tmean = t, tmin = t;
                FML::MaxOverTasks(&tmax);
                FML::MinOverTasks(&tmin);
                FML::SumOverTasks(&tmean);
                if (FML::ThisTask == 0)
                    std::cout << "# [FoF profile] " << label << ": max " << tmax << " s, mean " << tmean / FML::NTasks
                              << " s, min " << tmin << " s\n";
            }
            // How many groups we found
            if (FoF_verbose) {
                size_t nhalos = LocalFoFGroups.size();
                FML::SumOverTasks(&nhalos);
                if (FML::ThisTask == 0)
                    std::cout << "# We found a total of " << nhalos << " (" << LocalFoFGroups.size() << " on task 0)\n";
            }
        }

    } // namespace FOF
} // namespace FML

#endif
