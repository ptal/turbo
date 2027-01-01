// Copyright 2022 Pierre Talbot

#include <iostream>
#include "barebones_dive_and_solve.hpp"
#include "cpu_solving.hpp"

using namespace battery;

int main(int argc, char** argv) {
  try
  {
    Configuration<standard_allocator> config = parse_args(argc, argv);
    if(config.print_statistics) {
      printf("%%%%%%mzn-stat: command_line=\"");
      config.print_commandline(argv[0]);
      printf("\"\n");
    }
    switch(config.arch) {
      case Arch::BAREBONES:
        barebones::barebones_dive_and_solve(config);
        break;
      case Arch::CPU3:
        cpu_solve3(config);
        break;
    }
  }
  catch (std::exception &e)
  {
    std::cout.flush();
    std::cerr << "%% ERROR: " << e.what() << std::endl;
    exit(EXIT_FAILURE);
  }
  return 0;
}
