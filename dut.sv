//32x32 file 
module dut #(
  parameter int DRAM_ADDRESS_WIDTH = 32,
  parameter int SRAM_ADDRESS_WIDTH = 10,
  parameter int DRAM_DQ_WIDTH = 8,
  parameter int SRAM_DATA_WIDTH = 32
)(
  // System Signals
  input  wire                             clk           ,
  input  wire                             reset_n       , 
 
  // Control signals
  input  wire                             start         ,
  output reg                             ready         ,

  // DRAM Input memory interface
  output reg   [1:0]                     input_CMD     ,  // 2'b00=IDLE, 2'b01=READ, 2'b10=WRITE
  output reg  [DRAM_ADDRESS_WIDTH-1:0]   input_addr    ,
  input  wire   [DRAM_DQ_WIDTH-1:0]       input_dout    ,
  output reg   [DRAM_DQ_WIDTH-1:0]       input_din     ,
  output reg                             input_oe      ,

  // DRAM Output memory interface
  output reg   [1:0]                     output_CMD    ,  // 2'b00=IDLE, 2'b01=READ, 2'b10=WRITE
  output reg   [DRAM_ADDRESS_WIDTH-1:0]  output_addr   ,
  input  wire   [DRAM_DQ_WIDTH-1:0]       output_dout   ,
  output reg   [DRAM_DQ_WIDTH-1:0]       output_din    ,
  output reg                             output_oe     ,
// ------------------------------------------------------------
// ------------------------------------------------------------
  // Port A: Read Port 
   output reg  [SRAM_ADDRESS_WIDTH-1 :0] read_address  ,
   input  wire  [SRAM_DATA_WIDTH-1 :0]    read_data     ,
   output reg                            read_enable   , 
  
  //---------------------------------------------------------------
  // Port B: Write Port 
  output    reg  [SRAM_ADDRESS_WIDTH-1 :0] write_address ,
  output   reg  [SRAM_DATA_WIDTH-1 :0]    write_data    ,
  output   reg                            write_enable          

  
);
 // Sram Tie off. Do not change this it you are not using the SRAM
   //always@(posedge clk) begin
   always@(posedge clk) begin
    read_address  <= 'b0;
    read_enable   <= 'b0;
    write_address <= 'b0;
    write_enable  <= 'b0;
    write_data  <= 'b0;
  end
  
 
 localparam [3:0]                                         // 3-bit FSM needed for 7 states 
 STATE_WAIT = 4'h0,
 STATE_READY = 4'h1,
 STATE_READ_KERNEL = 4'h2,
 STATE_GEN_CONV_BASE_ADDR = 4'h3, 
 STATE_READ_IP = 4'h4,
 STATE_CONVOLUTION = 4'h5,
 STATE_RELU_AVG_POOLING = 4'h6 ,
 STATE_OP_WRITE = 4'h7 , 
 STATE_SEND_WRITE = 4'h8 ; 

 reg [3:0] curr_state;
 reg [3:0] ns_state;

 //Kernel Counters 
 reg [5:0] kern_counter;
 reg [5:0] ns_kern_counter;

 //Array for input address datapath 
//  reg [DRAM_ADDRESS_WIDTH-1:0] addr_in;
//  reg [DRAM_ADDRESS_WIDTH-1:0] ns_addr_in; 

//Arrays for the kernel value
reg signed [15:0] [DRAM_DQ_WIDTH-1:0] kernel_val;
reg signed [15:0] [DRAM_DQ_WIDTH-1:0] ns_kernel_val;

//Read counter 1024x8 
reg [15:0] read_counter;
reg [15:0] ns_read_counter; 

//Convolution Address Counter 
reg [31:0] conv_base_addr_counter; 
reg [31:0] ns_conv_base_addr_counter;

//Input Read Counter - 8 bytes --- 0 to 1023 
reg [15:0] input_read_counter;
reg [15:0] ns_input_read_counter;

//Command Counter  --- 14 read cycles (0 to 13)
reg [7:0] cmd_counter;
reg [7:0] ns_cmd_counter;

//Input Register File --- 8(rows) x 1024(columns)
reg signed [255:0] [7:0] input_tile;
reg signed [255:0] [7:0] ns_input_tile;

//Convolution Group Tile Base 
reg [11:0] conv_grp_tile_base_counter;
reg [11:0] ns_conv_grp_tile_base_counter;

//Convolution Registers
reg signed [15:0] conv_out_1;
reg signed [15:0] conv_out_2;
reg signed [15:0]  conv_out_3;
reg signed [15:0]  conv_out_4;

reg signed [15:0] ns_conv_out_1;
reg signed [15:0] ns_conv_out_2;
reg signed [15:0]  ns_conv_out_3;
reg signed [15:0]  ns_conv_out_4;

//ReLU Registers  -------- COMBINATIONAL 
reg signed [15:0] relu_conv_out_1;
reg signed [15:0] relu_conv_out_2;
reg signed [15:0] relu_conv_out_3;
reg signed [15:0] relu_conv_out_4;


//Avg Pooling Register ----- COMBINATIONAL + SEQUENTIAL 
reg signed [15:0] sum_for_avg ;
reg signed [15:0] avg_pooling_output ;
reg signed [15:0] ns_avg_pooling_output ;

//Output 8x8 Bytes Register ---------- SEQUENTIAL 
reg signed [15:0] temp;
reg signed [7:0] [7:0] output_write;
reg signed [7:0] [7:0] ns_output_write;

reg [7:0] output_write_counter;
reg [7:0] ns_output_write_counter; 


reg [7:0] send_write_counter; 
reg [7:0] ns_send_write_counter; 

reg [31:0] send_write_addr; 
reg [31:0] ns_send_write_addr; 

/* SEQUENTIAL LOGIC */
always@(posedge clk or negedge reset_n) begin

  if(reset_n == 1'b0)begin 
    curr_state <= STATE_WAIT;
  end

  else begin 
    curr_state <= ns_state;
  end

end

/* COMBINATIONAL LOGIC */

always@(*) begin

//    ready = 1'b0;

//    input_oe = 1'b0;
//    input_CMD = 2'b00;
//    input_addr = 32'h0;
//    input_din = 8'h0; 

//    output_oe = 1'b0; 
//    output_CMD  = 2'b00;
//    output_addr = 32'h0;
//    output_din = 8'h0; 

      
  casex(curr_state)

      //0th state 
      STATE_WAIT : begin 
                  ready = 1'b1;

                input_oe = 1'b0;
                input_CMD = 2'b00;
                input_addr = 32'h0;
                input_din = 8'h0; 

                output_oe = 1'b0; 
                output_CMD  = 2'b00;
                output_addr = 32'h0;
                output_din = 8'h0; 
                ns_state = ((start == 1'b1) && (ready == 1'b1)) ? (STATE_READY) : (STATE_WAIT) ;

      end 

      //1st state
      STATE_READY : begin 
                    ready = 1'b0;
    
                    input_oe = 1'b0;
                    input_CMD = 2'b00;
                    input_addr = 32'h0;
                    input_din = 8'h0; 

                    output_oe = 1'b0; 
                    output_CMD  = 2'b00;
                    output_addr = 32'h0;
                    output_din = 8'h0; 
                    ns_state = STATE_READ_KERNEL ;

      end

      //2nd state
      STATE_READ_KERNEL : begin 
                          ready = 1'b0;
                          input_oe = 1'b0;

                          output_oe = 1'b0; 
                          output_CMD  = 2'b00;
                          output_addr = 32'h0;
                          output_din = 8'h0; 
                          
                          if (kern_counter == 6'd0) begin 

                              input_addr = 32'h00000000;
                              input_CMD = 2'b01;
                              input_oe = 1'b0;
                              //$display("Time=%0t | counter=%0d | addr=%h | cmd=%b | oe=%b", $time, kern_counter, input_addr, input_CMD, input_oe);
                          end 

                          else if (kern_counter == 6'd8) begin 

                              input_addr = 32'h00000008;
                              input_CMD = 2'b01;
                              input_oe = 1'b0;
                              //$display("Time=%0t | counter=%0d | addr=%h | cmd=%b | oe=%b", $time, kern_counter, input_addr, input_CMD, input_oe);

                          end 
                          else begin 

                              input_addr = 32'h0;
                              input_CMD = 2'b00;
                              // $display("Time=%0t | counter=%0d | addr=%h | cmd=%b | oe=%b", $time, kern_counter, input_addr, input_CMD, input_oe);

                          end 
                          
                          ns_state = ((kern_counter == 6'd21) ? (STATE_GEN_CONV_BASE_ADDR) : (STATE_READ_KERNEL));
                
      end 

      //3rd state
      STATE_GEN_CONV_BASE_ADDR : begin

                    ready = 1'b0;
    
                    input_oe = 1'b0;
                    input_CMD = 2'b00;
                    input_addr = 32'h0;
                    input_din = 8'h0; 

                    output_oe = 1'b0; 
                    output_CMD  = 2'b00;
                    output_addr = 32'h0;
                    output_din = 8'h0; 
                    // $display("Time=%0t | state = state_gen_conv_base_addr | read_counter=%0d | conv_base_addr=%d ", $time, read_counter, conv_base_addr_counter );
                    ns_state = STATE_READ_IP ;
      end

      //4th state 
      STATE_READ_IP : begin

                    ready = 1'b0;
                    input_din = 8'h0; 

                    output_oe = 1'b0; 
                    output_CMD  = 2'b00;
                    output_addr = 32'h0;
                    output_din = 8'h0; 

                    if(cmd_counter == 8'd0)begin 
                          input_oe = 1'b0;
                          input_CMD = 2'b01;
                          input_addr = (conv_base_addr_counter + (input_read_counter << 3) + 32'd16);
                    end 
                    else begin
                            input_oe = 1'b0;
                            input_CMD = 2'b00;
                            input_addr = input_addr;
                    end 
                    //$display("Time=%0t | state = state_read_ip | input_read_counter=%0d | cmd_counter=%0d | conv_base_addr=%d | input_addr =%0d", $time, input_read_counter, cmd_counter , conv_base_addr_counter , input_addr );
                    ns_state =((cmd_counter == 8'd13) && (input_read_counter == 16'd31)) ? STATE_CONVOLUTION : STATE_READ_IP;
      end

      //5th state
      STATE_CONVOLUTION : begin 

                    ready = 1'b0;
    
                    input_oe = 1'b0;
                    input_CMD = 2'b00;
                    input_addr = 32'h0;
                    input_din = 8'h0; 

                    output_oe = 1'b0; 
                    output_CMD  = 2'b00;
                    output_addr = 32'h0;
                    output_din = 8'h0; 
                    //$display("Time=%0t | state = convolution | read_counter =0%d ", $time, read_counter );
                    //$display("Time=%0t | state = convolution | read_counter =0%d ", $time, read_counter ); 
                  //   $display("T=%0t | conv_base_addr=%d |conv_grp_tile_base= %0d ", $time, conv_base_addr_counter , conv_grp_tile_base_counter); 
                  //   $display("T=%0t | base=%0d | input_val=%0h", $time, conv_grp_tile_base_counter,input_tile[conv_grp_tile_base_counter + 32]);
                  //   $display("T=%0t | base=%0d | input_val=%0h", $time, conv_grp_tile_base_counter,input_tile[conv_grp_tile_base_counter + 32+ 1]);
                  //   $display("T=%0t | base=%0d | input_val=%0h", $time, conv_grp_tile_base_counter,input_tile[conv_grp_tile_base_counter + 32 + 2]); 
                  //   $display("T=%0t | base=%0d | input_val=%0h", $time, conv_grp_tile_base_counter,input_tile[conv_grp_tile_base_counter + 32 + 3]);
                    ns_state = STATE_RELU_AVG_POOLING ;
      end 


      //6th state
      STATE_RELU_AVG_POOLING : begin 

                        ready = 1'b0;
    
                        input_oe = 1'b0;
                        input_CMD = 2'b00;
                        input_addr = 32'h0;
                        input_din = 8'h0; 

                        output_oe = 1'b0; 
                        output_CMD  = 2'b00;
                        output_addr = 32'h0;
                        output_din = 8'h0; 
                        //$display("T=%0t | conv_out_1 = %0d (hex=%0h)", $time, conv_out_1, conv_out_1);

                        ns_state = STATE_OP_WRITE ;
      end 

      //7th state 
      STATE_OP_WRITE : begin
                    ready = 1'b0;
    
                    input_oe = 1'b0;
                    input_CMD = 2'b00;
                    input_addr = 32'h0;
                    input_din = 8'h0; 

                    output_oe = 1'b0; 
                    output_CMD  = 2'b00;
                    output_addr = 32'h0;
                    output_din = 8'h0; 


                  if ( output_write_counter == 8'd7 ) begin
                  //      if ( (read_counter < 16'd7) && (conv_grp_tile_base_counter == 12'd125)) begin                //correction ..... the address will not update once the read_counter reaches 6 so just < 6 condition 
                  //             //$display("Time=%0t | state = state_op_write_ns_gen | conv_grp_tile_base_counter=%0d ", $time , conv_grp_tile_base_counter);
                  //             ns_state = STATE_GEN_CONV_BASE_ADDR; 
                  //       end 
                  //       else if ((read_counter == 16'd7) && (conv_grp_tile_base_counter == 12'd157))begin
                  //             //$d isplay("Time=%0t | state= state_op_write_ns_conv" , $time);
                  //             ns_state = STATE_SEND_WRITE;
                  //       end
                        ns_state = STATE_SEND_WRITE;
                  end 
                  else begin              //if write counter is not full then go to convolution
                        //$display("Time=%0t | state = state_op_write_ns_send_write | output_write_counter=%0d ", $time , output_write_counter);
                        ns_state = STATE_CONVOLUTION; 
                  end
                 
      end 

      // //8th state 
      STATE_SEND_WRITE : begin
            
            ready = 1'b0;
    
            input_oe = 1'b0;
            input_CMD = 2'b00;
            input_addr = 32'h0;
            input_din = 8'h0; 
            

            if (send_write_counter == 8'd0 ) begin
                  output_oe = 1'b0;
                  output_din = 8'h0;
                  output_CMD = 2'b10; 
                  output_addr = send_write_addr;      
            end 
            else if ( send_write_counter >=8'd6 && send_write_counter <= 8'd13) begin
                  output_oe = 1'b1;
                  output_din = output_write[send_write_counter - 8'd6];
                  output_CMD = 2'b00;
                  output_addr = 32'h0 ;
            end

            else begin 
                  output_oe   = 1'b0;
                  output_din  = 8'h0;
                  output_CMD  = 2'b00;
                  output_addr = 32'h0;
            end 

            if (send_write_counter == 8'd13) begin
                  if ( (read_counter == 16'd7) && (conv_grp_tile_base_counter == 12'd157)) begin
                        ns_state = STATE_WAIT; 
                  end
                  else if ( (read_counter < 16'd7) && (conv_grp_tile_base_counter == 12'd125 )) begin
                        ns_state = STATE_GEN_CONV_BASE_ADDR;
                  end
                  else if ((read_counter < 16'd7 ) && (conv_grp_tile_base_counter < 12'd125))begin
                        ns_state = STATE_CONVOLUTION;
                  end
                  else begin 
                        ns_state = STATE_WAIT ; 
                  end 
            end

      end
      

      default : ns_state = STATE_WAIT; 
  endcase
end


// -------------------------------------------
//                 KERNEL COUNTER 
// -------------------------------------------

/* SEQUENTIAL LOGIC */
always@(posedge clk or negedge reset_n) begin

        if(reset_n == 1'b0) begin 
              kern_counter <= 6'd0;
        end 

        else begin 
            kern_counter <= ns_kern_counter;
        end         
end

/* COMBINATIONAL LOGIC */
always@(*) begin 

        if(curr_state == STATE_READ_KERNEL) begin
                  if ( kern_counter == 6'd21)  begin 
                        ns_kern_counter = 6'd0;
                  end 
                  else begin 
                        ns_kern_counter = kern_counter + 6'd1;
                  end 
                 
        end 

        else begin 
              ns_kern_counter = 6'd0;
        end 

end


// -------------------------------------------
//              KERNEL VALUE DATAPATH  
// -------------------------------------------


/* SEQUENTIAL LOGIC */

always@(posedge clk or negedge reset_n) begin

        if(reset_n == 0) begin 

          kernel_val <= 128'h0;  // kernel_val[0] <= 8'h0; ....... kernel_val[15] <= 8'h0; 

        end

        else begin 

          kernel_val <= ns_kernel_val; // kernel_val[0] <= ns_kernel_val[0]; ....... kernel_val[15] <= ns_kernel_val[15];
      
        end
end

// COMBINATIONAL LOGIC 

always@(*) begin 

    ns_kernel_val = kernel_val;
    /* else not required as the elements are initialised for kernel_val so no latch will be formed */
  
      if((kern_counter >= 6'd6) && (kern_counter <= 6'd21)) begin
        ns_kernel_val[kern_counter - 6'd6] = input_dout ;
      end
              
end


// -------------------------------------------
//              READ COUNTER  
// -------------------------------------------

/* SEQUENTIAL LOGIC */
always@(posedge clk or negedge reset_n) begin 
      if(reset_n == 1'b0) begin 
            read_counter <= 16'h0;
      end 
      else begin 
            read_counter <= ns_read_counter ;
      end 
end

/*COMBINATIONAL LOGIC*/
always@(*)begin
    ns_read_counter = read_counter;

    if(curr_state == STATE_GEN_CONV_BASE_ADDR) begin 
       if((read_counter >= 16'd0) && (read_counter < 16'd7 )) begin                     //CORRECTION IN READ COUNTER ADDED THE CONDITION FOR READ_COUNTER =0 AS IT WAS INCREEMENTING BEFORE COMPLETE WORKING OF THAT COUNTER CYCLE 6 ka 7 
            ns_read_counter = read_counter + 16'h1;
        end 
        else if(read_counter == 16'd7) begin
            ns_read_counter = 16'h0;
        end   
    end 
end 


// -------------------------------------------
//        READ ADDRESS COUNTER  
// -------------------------------------------

/* SEQUENTIAL LOGIC */
always@(posedge clk or negedge reset_n)begin 
            if(reset_n == 1'b0)begin 
                conv_base_addr_counter <= 32'h0 ;
            end 
            else begin 
                 conv_base_addr_counter <= ns_conv_base_addr_counter ;
            end 
end 

/* COMBINATIONAL LOGIC */
always@(*)begin 
        ns_conv_base_addr_counter = conv_base_addr_counter ;

        if(curr_state == STATE_GEN_CONV_BASE_ADDR) begin
            if(read_counter == 16'd0)begin                                    //CORRECTION IN CONV_BASE_ADDR_COUNTER ADDED THE CONDITION FOR READ_COUNTER =0 AS INITIALLY THE ADDRESS SHOULD BE ZERO 
                  ns_conv_base_addr_counter = 32'h0 ;
            end 
            if((read_counter > 16'd0) && (read_counter < 16'd7)) begin 
                  ns_conv_base_addr_counter = conv_base_addr_counter + 32'd128;
            end 
            else if(read_counter == 16'd7) begin  
                  ns_conv_base_addr_counter = 32'h0;
            end  
        end 
end 

// -------------------------------------------
//              INPUT READ COUNTER  
// -------------------------------------------

/* SEQUENTIAL LOGIC */
always@(posedge clk or negedge reset_n)begin 
  if(reset_n == 1'b0)begin 
        input_read_counter <= 16'd0 ;
  end 
  else begin 
        input_read_counter <= ns_input_read_counter ;
  end 
end 
/* COMBINATIONAL LOGIC */
always@(*)begin 
    ns_input_read_counter = input_read_counter ;
    if(curr_state == STATE_READ_IP)begin 
            if ( (cmd_counter == 8'd13) && (input_read_counter == 16'd31))begin 
                  ns_input_read_counter = 16'd0;
            end 
            
            else if(cmd_counter == 8'd13)begin 
                  ns_input_read_counter = input_read_counter + 16'h1;
            end 
    end 
end 

// -------------------------------------------
//              COMMAND COUNTER  
// -------------------------------------------

/* SEQUENTIAL LOGIC */
always@(posedge clk or negedge reset_n)begin 
      if(reset_n == 1'b0)begin 
              cmd_counter <= 8'd0 ;
      end 
      else begin 
              cmd_counter <= ns_cmd_counter ;
      end 
end 

/* COMBINATIONAL LOGIC */
always@(*) begin 
    ns_cmd_counter = cmd_counter ;
    if(curr_state == STATE_READ_IP)begin 
          if(cmd_counter < 8'd13)begin 
                  ns_cmd_counter = cmd_counter + 8'd1 ;
          end 
          else begin 
                  ns_cmd_counter = 8'd0 ; 
          end 
    end 
end 

// -------------------------------------------
//           REGISTER FILE DATAPATH   
// -------------------------------------------

/* SEQUENTIAL LOGIC */
always@(posedge clk or negedge reset_n)begin
      if(reset_n == 1'b0) begin 
            input_tile <= 65536'd0 ;
      end 
      else begin
            input_tile <= ns_input_tile ;
      end
end 

/* COMBINATIONAL LOGIC */
always@(*)begin 
      ns_input_tile = input_tile ; 
      if (curr_state == STATE_READ_IP) begin
            if((cmd_counter >= 8'd6) && (cmd_counter <= 8'd13))begin 
                  ns_input_tile[(input_read_counter << 3) + (8'd13 - cmd_counter)] = input_dout ;
            end 
      end 
end 

// -------------------------------------------
//   CONVOLUTION GROUP TILE COUNTER DATAPATH   
// -------------------------------------------

/* SEQUENTIAL LOGIC */
always@(posedge clk or negedge reset_n) begin 
      if(reset_n == 1'b0) begin 
          conv_grp_tile_base_counter <= 12'd0 ;
      end 
      else begin
            conv_grp_tile_base_counter <= ns_conv_grp_tile_base_counter ;
      end 
end 

/* COMBINATIONAL LOGIC */
always@(*) begin 
      ns_conv_grp_tile_base_counter = conv_grp_tile_base_counter ;
      if (curr_state == STATE_GEN_CONV_BASE_ADDR) begin
        ns_conv_grp_tile_base_counter = 12'd0;  
      end 
      else if( curr_state == STATE_CONVOLUTION)begin 
             if(read_counter == 16'd7)begin                        //correction.........I will come to read_counter = 7 only once at the end of my FSM 
                  if ((conv_grp_tile_base_counter == 12'd29) || (conv_grp_tile_base_counter == 12'd61) || (conv_grp_tile_base_counter == 12'd93) || (conv_grp_tile_base_counter == 12'd125)) begin
                        ns_conv_grp_tile_base_counter = conv_grp_tile_base_counter + 12'd4;
                  end 
                  else if (conv_grp_tile_base_counter == 12'd157) begin 
                        ns_conv_grp_tile_base_counter = 12'd0;
                  end 
                  else begin 
                        ns_conv_grp_tile_base_counter  = conv_grp_tile_base_counter + 12'd1 ;
                  end 
            end 
            else begin                                            //if read_counter is 0 to 6 
                  if ((conv_grp_tile_base_counter == 12'd29) || (conv_grp_tile_base_counter == 12'd61) || (conv_grp_tile_base_counter == 12'd93)) begin
                        ns_conv_grp_tile_base_counter = conv_grp_tile_base_counter + 12'd4;
                  end 
                  else if (conv_grp_tile_base_counter == 12'd125) begin 
                        ns_conv_grp_tile_base_counter = 12'd0;
                  end 
                  else begin 
                        ns_conv_grp_tile_base_counter  = conv_grp_tile_base_counter + 12'd1 ;
                  end 
            end  
      end 
end 

// -------------------------------------------
//   CONVOLUTION OUTPUT 1 DATAPATH   
// -------------------------------------------

/* SEQUENTIAL LOGIC */
always@(posedge clk or negedge reset_n) begin 
      if(reset_n == 1'b0)begin 
            conv_out_1 <= 16'd0 ;
      end 
      else begin 
            conv_out_1 <= ns_conv_out_1 ;
      end 
end 

/* COMBINATIONAL LOGIC */
always@(*) begin 
      //add signed to all
      ns_conv_out_1 = conv_out_1 ;
      if (curr_state == STATE_CONVOLUTION) begin 
            ns_conv_out_1 =( $signed(kernel_val[0])  * $signed(input_tile[ns_conv_grp_tile_base_counter - 1]) ) +
                           ( $signed(kernel_val[1])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 1 - 1]) ) +
                           ( $signed(kernel_val[2])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 2 - 1]) ) +
                           ( $signed(kernel_val[3])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 3 - 1]) ) +

                           ( $signed(kernel_val[4])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 32 - 1   ]) ) +
                           ( $signed(kernel_val[5])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 32 + 1 - 1]) ) +
                           ( $signed(kernel_val[6])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 32 + 2 - 1]) ) +
                           ( $signed(kernel_val[7])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 32 + 3 - 1]) ) +

                           ( $signed(kernel_val[8])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 64 - 1   ]) ) +
                           ( $signed(kernel_val[9])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 64 + 1 - 1]) ) +
                           ( $signed(kernel_val[10]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 64 + 2 - 1]) ) +
                           ( $signed(kernel_val[11]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 64 + 3 - 1]) ) +

                           ( $signed(kernel_val[12]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 96 - 1    ]) ) +
                           ( $signed(kernel_val[13]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 96 + 1 - 1]) ) +
                           ( $signed(kernel_val[14]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 96 + 2 - 1]) ) +
                           ( $signed(kernel_val[15]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 96 + 3 - 1]) );

      end 
end 

// -------------------------------------------
//   CONVOLUTION OUTPUT 2 DATAPATH   
// -------------------------------------------

/* SEQUENTIAL LOGIC */
always@(posedge clk or negedge reset_n) begin 
      if(reset_n == 1'b0)begin 
            conv_out_2 <= 16'd0 ;
      end 
      else begin 
            conv_out_2 <= ns_conv_out_2 ;
      end 
end 

/* COMBINATIONAL LOGIC */
always@(*) begin 
      ns_conv_out_2 = conv_out_2 ;
      if (curr_state == STATE_CONVOLUTION) begin 
           if ((ns_conv_grp_tile_base_counter == 12'd29) || (ns_conv_grp_tile_base_counter == 12'd61) || (ns_conv_grp_tile_base_counter == 12'd93) || (ns_conv_grp_tile_base_counter == 12'd125))begin 
                  ns_conv_out_2 = 16'd0 ;
           end 
           else begin 
                  ns_conv_out_2 =   ( $signed(kernel_val[0])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 1  - 1       ]) ) +
                                    ( $signed(kernel_val[1])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 1 + 1  - 1   ]) ) +
                                    ( $signed(kernel_val[2])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 1 + 2 - 1    ]) ) +
                                    ( $signed(kernel_val[3])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 1 + 3  - 1   ]) ) +

                                    ( $signed(kernel_val[4])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 1 + 32 - 1   ]) ) +
                                    ( $signed(kernel_val[5])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 1 + 32 + 1 - 1]) ) +
                                    ( $signed(kernel_val[6])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 1 + 32 + 2 - 1]) ) +
                                    ( $signed(kernel_val[7])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 1 + 32 + 3 - 1]) ) +

                                    ( $signed(kernel_val[8])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 1 + 64 - 1  ]) ) +
                                    ( $signed(kernel_val[9])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 1 + 64 + 1 - 1]) ) +
                                    ( $signed(kernel_val[10]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 1 + 64 + 2 - 1]) ) +
                                    ( $signed(kernel_val[11]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 1 + 64 + 3 - 1]) ) +

                                    ( $signed(kernel_val[12]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 1 + 96 - 1   ]) ) +
                                    ( $signed(kernel_val[13]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 1 + 96 + 1 - 1]) ) +
                                    ( $signed(kernel_val[14]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 1 + 96 + 2 - 1]) ) +
                                    ( $signed(kernel_val[15]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 1 + 96 + 3 - 1]) );
           end
      end 
end 

// -------------------------------------------
//   CONVOLUTION OUTPUT 3 DATAPATH   
// -------------------------------------------

/* SEQUENTIAL LOGIC */
always@(posedge clk or negedge reset_n) begin 
      if(reset_n == 1'b0)begin 
            conv_out_3 <= 16'd0 ;
      end 
      else begin 
            conv_out_3 <= ns_conv_out_3 ;
      end 
end 

/* COMBINATIONAL LOGIC */
always@(*) begin 
      ns_conv_out_3 = conv_out_3;
      if (curr_state == STATE_CONVOLUTION) begin 
            if (ns_conv_grp_tile_base_counter >= 12'd129)begin 
                  ns_conv_out_3 = 16'd0;
            end 
            else begin 
                  ns_conv_out_3 = ( $signed(kernel_val[0])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 32 - 1       ]) ) +
                                    ( $signed(kernel_val[1])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 32 + 1 - 1   ]) ) +
                                    ( $signed(kernel_val[2])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 32 + 2  - 1  ]) ) +
                                    ( $signed(kernel_val[3])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 32 + 3 - 1   ]) ) +

                                    ( $signed(kernel_val[4])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 64  - 1      ]) ) +
                                    ( $signed(kernel_val[5])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 64 + 1 - 1   ]) ) +
                                    ( $signed(kernel_val[6])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 64 + 2  - 1  ]) ) +
                                    ( $signed(kernel_val[7])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 64 + 3 - 1   ]) ) +

                                    ( $signed(kernel_val[8])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 96  - 1      ]) ) +
                                    ( $signed(kernel_val[9])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 96 + 1 - 1   ]) ) +
                                    ( $signed(kernel_val[10]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 96 + 2  - 1  ]) ) +
                                    ( $signed(kernel_val[11]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 96 + 3  - 1  ]) ) +

                                    ( $signed(kernel_val[12]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 128  - 1     ]) ) +
                                    ( $signed(kernel_val[13]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 128 + 1 - 1  ]) ) +
                                    ( $signed(kernel_val[14]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 128 + 2 - 1  ]) ) +
                                    ( $signed(kernel_val[15]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 128 + 3 - 1  ]) );
            end 
      end 
end 

// -------------------------------------------
//   CONVOLUTION OUTPUT 4 DATAPATH   
// -------------------------------------------

/* SEQUENTIAL LOGIC */
always@(posedge clk or negedge reset_n) begin 
      if(reset_n == 1'b0)begin 
            conv_out_4 <= 16'd0 ;
      end 
      else begin 
            conv_out_4 <= ns_conv_out_4 ;
      end 
end 


/* COMBINATIONAL LOGIC */
always@(*) begin 
      ns_conv_out_4 = conv_out_4;
      if (curr_state == STATE_CONVOLUTION) begin
            if ((ns_conv_grp_tile_base_counter == 12'd29) || (ns_conv_grp_tile_base_counter == 12'd61) || (ns_conv_grp_tile_base_counter == 12'd93)|| (ns_conv_grp_tile_base_counter == 12'd125))begin 
                  ns_conv_out_4 = 16'd0 ;
            end
            else if (ns_conv_grp_tile_base_counter >= 12'd129)begin 
                  ns_conv_out_4 = 16'd0;
            end  
            else begin 
                  ns_conv_out_4 =   ( $signed(kernel_val[0])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 32 + 1 - 1   ]) ) +
                                    ( $signed(kernel_val[1])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 32 + 1 + 1 - 1]) ) +
                                    ( $signed(kernel_val[2])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 32 + 1 + 2 - 1]) ) +
                                    ( $signed(kernel_val[3])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 32 + 1 + 3 - 1]) ) +

                                    ( $signed(kernel_val[4])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 64 + 1 - 1   ]) ) +
                                    ( $signed(kernel_val[5])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 64 + 1 + 1 - 1]) ) +
                                    ( $signed(kernel_val[6])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 64 + 1 + 2 - 1]) ) +
                                    ( $signed(kernel_val[7])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 64 + 1 + 3 - 1]) ) +

                                    ( $signed(kernel_val[8])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 96 + 1 - 1   ]) ) +
                                    ( $signed(kernel_val[9])  * $signed(input_tile[ns_conv_grp_tile_base_counter + 96 + 1 + 1 - 1]) ) +
                                    ( $signed(kernel_val[10]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 96 + 1 + 2 - 1]) ) +
                                    ( $signed(kernel_val[11]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 96 + 1 + 3 - 1]) ) +

                                    ( $signed(kernel_val[12]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 128 + 1 - 1   ]) ) +
                                    ( $signed(kernel_val[13]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 128 + 1 + 1 - 1]) ) +
                                    ( $signed(kernel_val[14]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 128 + 1 + 2 - 1]) ) +
                                    ( $signed(kernel_val[15]) * $signed(input_tile[ns_conv_grp_tile_base_counter + 128 + 1 + 3 - 1]) );
            end
      end 
end 

// -------------------------------------------------------
//                ReLU + AVG Pooling DATAPATH   
// -------------------------------------------------------
always@(*) begin
      relu_conv_out_1 = 16'd0;
      if(curr_state == STATE_RELU_AVG_POOLING) begin 
            if ((conv_out_1 > - 4 ) && (conv_out_1 <= 0)) begin 
                  relu_conv_out_1 = 16'd0 ;
            end 
            else if (conv_out_1 > 0) begin 
                  relu_conv_out_1 = conv_out_1 ;
            end 
            else if (conv_out_1 <= -4) begin 
                  relu_conv_out_1 = ($signed(conv_out_1) >>> 2) ;
            end 
      end 
end  

always@(*) begin
      relu_conv_out_2 = 16'd0;
      if(curr_state == STATE_RELU_AVG_POOLING) begin 
            if ((conv_out_2 > - 4 ) && (conv_out_2 <= 0)) begin 
                  relu_conv_out_2 = 16'd0 ;
            end 
            else if (conv_out_2 > 0) begin 
                  relu_conv_out_2 = conv_out_2 ;
            end 
            else if (conv_out_2 <= -4) begin 
                  relu_conv_out_2 = ($signed(conv_out_2 ) >>> 2) ;
            end 
      end 
end  

always@(*) begin
      relu_conv_out_3 = 16'd0;
      if(curr_state == STATE_RELU_AVG_POOLING) begin 
            if ((conv_out_3 > - 4 ) && (conv_out_3 <= 0)) begin 
                  relu_conv_out_3 = 16'd0 ;
            end 
            else if (conv_out_3 > 0) begin 
                  relu_conv_out_3 = conv_out_3 ;
            end 
            else if (conv_out_3 <= -4) begin 
                  relu_conv_out_3 = $signed(conv_out_3) >>> 2 ;
            end 
      end 
end  

always@(*) begin
      relu_conv_out_4 = 16'd0;
      if(curr_state == STATE_RELU_AVG_POOLING) begin 
            if ((conv_out_4 > - 4 ) && (conv_out_4 <= 0)) begin 
                  relu_conv_out_4 = 16'd0 ;
            end 
            else if (conv_out_4 > 0) begin 
                  relu_conv_out_4 = conv_out_4 ;
            end 
            else if (conv_out_4 <= -4) begin 
                  relu_conv_out_4 = ($signed(conv_out_4) >>> 2) ;
            end 
      end 
end  


always@(posedge clk or negedge reset_n) begin
      if ( reset_n == 1'b0 ) begin
            avg_pooling_output <= 16'd0; 
      end 
      else begin
            avg_pooling_output <= ns_avg_pooling_output;
      end
      
      
end


always@(*) begin 
            sum_for_avg = ( relu_conv_out_1 + relu_conv_out_2 + relu_conv_out_3 + relu_conv_out_4 ) ;
            ns_avg_pooling_output = avg_pooling_output ;

            if (sum_for_avg >= 4) begin 
                  ns_avg_pooling_output = (sum_for_avg >>> 2); 
            end 
            else if ((sum_for_avg < 4) && (sum_for_avg > -4)) begin 
                  ns_avg_pooling_output = 16'd0 ;
            end
            else if (sum_for_avg <= -4) begin 
                  ns_avg_pooling_output = ($signed(sum_for_avg) >>> 2);
            end 
end  

// // -------------------------------------------------------
// //                OUTPUT WRITE DATAPATH   
// // -------------------------------------------------------


always@(posedge clk or negedge reset_n) begin
      if(reset_n == 1'b0) begin
            output_write_counter <= 8'd0; 
      end
      else begin
            output_write_counter <= ns_output_write_counter;
      end
      
      
end

always@(*) begin

      ns_output_write_counter = output_write_counter; 

      if ( curr_state == STATE_OP_WRITE) begin
            if ( output_write_counter == 8'd7 ) begin
                  ns_output_write_counter = 8'd0; 
            end
            else begin
                  ns_output_write_counter = output_write_counter + 8'd1; 
            end
      end
      

end

always@(posedge clk or negedge reset_n) begin
      if (reset_n == 1'b0 ) begin
            output_write <= 64'd0; 
      end 
      else begin
            output_write <= ns_output_write; 
      end
      
      
end

always@(*) begin

      ns_output_write = output_write; 

      if ( curr_state == STATE_OP_WRITE ) begin
            temp = $signed(avg_pooling_output);                         //correction ...... clamping logic 

            if(temp > 127)begin
                  ns_output_write[8'd7 - output_write_counter] = 127;
            end 
            else if (temp < -128) begin 
                  ns_output_write[8'd7 - output_write_counter] = -128;
            end 
            else begin 
                  ns_output_write[8'd7 - output_write_counter] = temp;
            end
      end 
      
end



// // // -------------------------------------------------------
// // //                SEND WRITE DATAPATH   
// // // -------------------------------------------------------


always@(posedge clk or negedge reset_n) begin
      if(reset_n == 1'b0) begin
         send_write_counter <= 8'd0;
      end
      else begin
         send_write_counter <= ns_send_write_counter; 
      end
      
end

always@(*) begin
      ns_send_write_counter = send_write_counter;
      if (curr_state == STATE_SEND_WRITE) begin
            if (send_write_counter == 8'd13) begin
                ns_send_write_counter = 8'd0;   
            end
            else begin
               ns_send_write_counter = send_write_counter + 8'd1;    
            end            
     end
      
      
end


always@(posedge clk or negedge reset_n) begin
      if(reset_n == 1'b0) begin
            send_write_addr <= 32'h0; 
      end
      else  begin
            send_write_addr <= ns_send_write_addr; 
      end
      
end

always@(*) begin
      ns_send_write_addr = send_write_addr; 
      if ((curr_state == STATE_SEND_WRITE) && (send_write_counter == 8'd13) ) begin
            ns_send_write_addr = send_write_addr + 32'h8; 
      end

end

endmodule
