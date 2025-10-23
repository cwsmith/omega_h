#include <Omega_h_library.hpp>
#include <Omega_h_mesh.hpp>
#include <Omega_h_build.hpp>
#include <Omega_h_array.hpp>
#include <Omega_h_for.hpp>
#include <iostream>

using namespace Omega_h;

static void print_separator() {
  std::cout << "\n" << std::string(60, '=') << "\n\n";
}

static void test_kokkos_view_to_read_to_set_tag() {
  std::cout << "Test: Kokkos View -> Read -> set_tag() copy count\n";
  std::cout << std::string(60, '-') << "\n";

  // Create a simple mesh
  Library lib;
  auto mesh = build_box(lib.world(), OMEGA_H_SIMPLEX, 1.0, 1.0, 0.0, 32, 32, 0);
  auto nverts = mesh.nverts();

  std::cout << "Mesh created with " << nverts << " vertices\n";

  // Add a tag to the mesh first
  mesh.add_tag<Real>(VERT, "test_field", 1);
  std::cout << "Tag 'test_field' added to mesh\n";

  std::cout << "\nStep 1: Create Kokkos View\n";
  View<Real*> kokkos_view("my_kokkos_view", nverts);
  std::cout << "  Kokkos View use_count: " << kokkos_view.use_count() << "\n";

  std::cout << "\nStep 2: Initialize view values on host\n";
  auto host_view = Kokkos::create_mirror_view(kokkos_view);
  for (LO i = 0; i < nverts; ++i) {
    host_view(i) = static_cast<Real>(i) * 2.0;
  }
  Kokkos::deep_copy(kokkos_view, host_view);
  std::cout << "  Kokkos View use_count after deep_copy: " << kokkos_view.use_count() << "\n";

  std::cout << "\nStep 3: Create Write<Real> from Kokkos View\n";
  Write<Real> write_array(kokkos_view);
  std::cout << "  Kokkos View use_count: " << kokkos_view.use_count() << "\n";
  std::cout << "  Write array use_count: " << write_array.use_count() << "\n";
  std::cout << "  Write array name: " << write_array.name() << "\n";

  std::cout << "\nStep 4: Create Read<Real> from Write<Real>\n";
  Read<Real> read_array(write_array);
  std::cout << "  Kokkos View use_count: " << kokkos_view.use_count() << "\n";
  std::cout << "  Write array use_count: " << write_array.use_count() << "\n";
  std::cout << "  Read array name: " << read_array.name() << "\n";

  std::cout << "\nStep 5: Call set_tag() with Read array\n";
  mesh.set_tag(VERT, "test_field", read_array);
  std::cout << "  Kokkos View use_count: " << kokkos_view.use_count() << "\n";
  std::cout << "  Write array use_count: " << write_array.use_count() << "\n";

  std::cout << "\nStep 6: Retrieve tag from mesh\n";
  auto retrieved_array = mesh.get_array<Real>(VERT, "test_field");
  std::cout << "  Kokkos View use_count: " << kokkos_view.use_count() << "\n";
  std::cout << "  Write array use_count: " << write_array.use_count() << "\n";
  std::cout << "  Retrieved array name: " << retrieved_array.name() << "\n";

  std::cout << "\nStep 7: Verify data integrity\n";
  HostRead<Real> host_retrieved(retrieved_array);
  bool data_correct = true;
  for (LO i = 0; i < nverts; ++i) {
    Real expected = static_cast<Real>(i) * 2.0;
    if (std::abs(host_retrieved[i] - expected) > 1e-10) {
      std::cout << "  ERROR: Data mismatch at index " << i
                << " (expected " << expected << ", got " << host_retrieved[i] << ")\n";
      data_correct = false;
      break;
    }
  }
  if (data_correct) {
    std::cout << "  Data verified: All values correct!\n";
  }

  std::cout << "\nStep 8: Clear local references\n";
  write_array = Write<Real>();
  read_array = Read<Real>();
  std::cout << "  Kokkos View use_count after clearing local refs: "
            << kokkos_view.use_count() << "\n";

  std::cout << "\nStep 9: Check if mesh still holds the data\n";
  auto mesh_array = mesh.get_array<Real>(VERT, "test_field");
  std::cout << "  Mesh array name: " << mesh_array.name() << "\n";
  std::cout << "  Kokkos View use_count: " << kokkos_view.use_count() << "\n";

  print_separator();
}

static void test_write_array_to_set_tag() {
  std::cout << "Test: Write array -> set_tag() copy count\n";
  std::cout << std::string(60, '-') << "\n";

  Library lib;
  auto mesh = build_box(lib.world(), OMEGA_H_SIMPLEX, 1.0, 1.0, 0.0, 2, 2, 0);
  auto nverts = mesh.nverts();

  std::cout << "Mesh created with " << nverts << " vertices\n";

  mesh.add_tag<Real>(VERT, "test_field2", 1);
  std::cout << "Tag 'test_field2' added to mesh\n";

  std::cout << "\nStep 1: Create Write<Real> array directly\n";
  Write<Real> write_array(nverts, "my_write_array");
  std::cout << "  Write array use_count: " << write_array.use_count() << "\n";
  std::cout << "  Write array name: " << write_array.name() << "\n";

  std::cout << "\nStep 2: Fill array with values\n";
  auto fill_func = OMEGA_H_LAMBDA(LO i) {
    write_array[i] = static_cast<Real>(i) * 3.0;
  };
  parallel_for(nverts, fill_func, "fill_array");
  std::cout << "  Write array use_count after fill: " << write_array.use_count() << "\n";

  std::cout << "\nStep 3: Create Read from Write\n";
  Read<Real> read_array(write_array);
  std::cout << "  Write array use_count: " << write_array.use_count() << "\n";

  std::cout << "\nStep 4: Call set_tag() with Read array\n";
  mesh.set_tag(VERT, "test_field2", read_array);
  std::cout << "  Write array use_count: " << write_array.use_count() << "\n";

  std::cout << "\nStep 5: Clear local references\n";
  write_array = Write<Real>();
  read_array = Read<Real>();

  std::cout << "\nStep 6: Retrieve from mesh and verify\n";
  auto mesh_array = mesh.get_array<Real>(VERT, "test_field2");
  std::cout << "  Mesh array name: " << mesh_array.name() << "\n";

  HostRead<Real> host_mesh(mesh_array);
  bool data_correct = true;
  for (LO i = 0; i < nverts; ++i) {
    Real expected = static_cast<Real>(i) * 3.0;
    if (std::abs(host_mesh[i] - expected) > 1e-10) {
      std::cout << "  ERROR: Data mismatch at index " << i << "\n";
      data_correct = false;
      break;
    }
  }
  if (data_correct) {
    std::cout << "  Data verified: All values correct!\n";
  }

  print_separator();
}

static void test_multiple_set_tag_calls() {
  std::cout << "Test: Multiple set_tag() calls - checking copy accumulation\n";
  std::cout << std::string(60, '-') << "\n";

  Library lib;
  auto mesh = build_box(lib.world(), OMEGA_H_SIMPLEX, 1.0, 1.0, 0.0, 2, 2, 0);
  auto nverts = mesh.nverts();

  std::cout << "Mesh created with " << nverts << " vertices\n";

  mesh.add_tag<Real>(VERT, "test_field3", 1);
  std::cout << "Tag 'test_field3' added to mesh\n";

  std::cout << "\nCreating Write array\n";
  Write<Real> write_array(nverts, "persistent_array");
  auto fill = OMEGA_H_LAMBDA(LO i) { write_array[i] = 1.0; };
  parallel_for(nverts, fill, "fill");

  std::cout << "Initial Write array use_count: " << write_array.use_count() << "\n";

  std::cout << "\nCalling set_tag() 5 times with the same array\n";
  for (int iter = 0; iter < 5; ++iter) {
    std::cout << "\n  Iteration " << (iter + 1) << ":\n";
    Read<Real> read_array(write_array);
    std::cout << "    Before set_tag - Write use_count: " << write_array.use_count() << "\n";

    mesh.set_tag(VERT, "test_field3", read_array);

    std::cout << "    After set_tag  - Write use_count: " << write_array.use_count() << "\n";

    // read_array goes out of scope here
  }

  std::cout << "\nFinal Write array use_count: " << write_array.use_count() << "\n";

  print_separator();
}

int main(int argc, char** argv) {
  auto lib = Library(&argc, &argv);

  std::cout << "\n";
  std::cout << "╔════════════════════════════════════════════════════════════╗\n";
  std::cout << "║   Omega_h Array Copy Count Test with Kokkos Backend       ║\n";
  std::cout << "╚════════════════════════════════════════════════════════════╝\n";

  test_kokkos_view_to_read_to_set_tag();
  //test_write_array_to_set_tag();
  //test_multiple_set_tag_calls();

  std::cout << "\n";
  std::cout << "╔════════════════════════════════════════════════════════════╗\n";
  std::cout << "║                     All Tests Complete                     ║\n";
  std::cout << "╚════════════════════════════════════════════════════════════╝\n";
  std::cout << "\n";

  return 0;
}
